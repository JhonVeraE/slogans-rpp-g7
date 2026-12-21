// atributos.js
// Los MISMOS 70 atributos de p7_atributos.py, calculados en JavaScript para que el navegador
// pueda clasificar el audio en vivo sin servidor:
//   20 estadisticas en el tiempo + 12 de la FFT + 26 MFCC (media y desviacion) + 12 chroma
// Los filtros mel y chroma se exportan desde librosa (modelo.json), asi los valores coinciden.
// Funciona en el navegador (window.Atributos) y en Node (require) para compararlo con Python.

(function (raiz) {
  "use strict";
  const SR = 16000;
  const BANDAS = [[0, 250], [250, 500], [500, 1000], [1000, 2000], [2000, 4000], [4000, 8000]];

  // ---------- FFT ----------
  // radix-2 iterativa con tablas de senos/cosenos guardadas (para 512 y 2048)
  const tablas = {};
  function tabla(n) {
    if (!tablas[n]) {
      const c = new Float64Array(n / 2), s = new Float64Array(n / 2), rev = new Uint32Array(n);
      for (let k = 0; k < n / 2; k++) { c[k] = Math.cos(-2 * Math.PI * k / n); s[k] = Math.sin(-2 * Math.PI * k / n); }
      const bits = Math.log2(n);
      for (let i = 0; i < n; i++) { let r = 0; for (let b = 0; b < bits; b++) r = (r << 1) | ((i >> b) & 1); rev[i] = r; }
      tablas[n] = { c, s, rev };
    }
    return tablas[n];
  }
  function fftPot2(re, im, inversa) {         // en el mismo arreglo
    const n = re.length, { c, s, rev } = tabla(n);
    for (let i = 0; i < n; i++) {
      const j = rev[i];
      if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    const sg = inversa ? -1 : 1;
    for (let tam = 2; tam <= n; tam <<= 1) {
      const mitad = tam >> 1, paso = n / tam;
      for (let i = 0; i < n; i += tam) {
        for (let j = 0, k = 0; j < mitad; j++, k += paso) {
          const wr = c[k], wi = sg * s[k];
          const a = i + j, b = a + mitad;
          const xr = re[b] * wr - im[b] * wi, xi = re[b] * wi + im[b] * wr;
          re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
        }
      }
    }
  }
  // largo cualquiera (16000) con el algoritmo de Bluestein, usando la radix-2 de largo 32768
  const chirps = {};
  function fft(re0, im0) {
    const n = re0.length;
    const re = Float64Array.from(re0), im = Float64Array.from(im0);
    if ((n & (n - 1)) === 0) { fftPot2(re, im, false); return [re, im]; }
    let m = 1; while (m < 2 * n - 1) m <<= 1;
    if (!chirps[n]) {
      const wr = new Float64Array(n), wi = new Float64Array(n);
      for (let k = 0; k < n; k++) { const a = -Math.PI * ((k * k) % (2 * n)) / n; wr[k] = Math.cos(a); wi[k] = Math.sin(a); }
      const br = new Float64Array(m), bi = new Float64Array(m);
      for (let k = 0; k < n; k++) { br[k] = wr[k]; bi[k] = -wi[k]; if (k) { br[m - k] = wr[k]; bi[m - k] = -wi[k]; } }
      fftPot2(br, bi, false);
      chirps[n] = { wr, wi, br, bi };
    }
    const { wr, wi, br, bi } = chirps[n];
    const ar = new Float64Array(m), ai = new Float64Array(m);
    for (let k = 0; k < n; k++) { ar[k] = re[k] * wr[k] - im[k] * wi[k]; ai[k] = re[k] * wi[k] + im[k] * wr[k]; }
    fftPot2(ar, ai, false);
    for (let k = 0; k < m; k++) { const r = ar[k] * br[k] - ai[k] * bi[k]; ai[k] = ar[k] * bi[k] + ai[k] * br[k]; ar[k] = r; }
    fftPot2(ar, ai, true);
    const oRe = new Float64Array(n), oIm = new Float64Array(n);
    for (let k = 0; k < n; k++) {
      const xr = ar[k] / m, xi = ai[k] / m;
      oRe[k] = xr * wr[k] - xi * wi[k]; oIm[k] = xr * wi[k] + xi * wr[k];
    }
    return [oRe, oIm];
  }

  function potenciaRfft(x) {           // |rfft(x)|^2, largo n/2 + 1
    const n = x.length;
    const [r, i] = fft(x, new Float64Array(n));
    const P = new Float64Array(Math.floor(n / 2) + 1);
    for (let k = 0; k < P.length; k++) P[k] = r[k] * r[k] + i[k] * i[k];
    return P;
  }

  // ---------- utilidades ----------
  const suma = (a) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return s; };
  function percentil(ordenado, q) {    // igual a np.percentile (interpolacion lineal)
    const pos = (ordenado.length - 1) * q / 100, lo = Math.floor(pos), hi = Math.ceil(pos);
    return ordenado[lo] + (ordenado[hi] - ordenado[lo]) * (pos - lo);
  }

  // ---------- a) estadisticas en el tiempo ----------
  function estadisticasTiempo(y) {
    const n = y.length;
    let mu = 0, mn = Infinity, mx = -Infinity, sa = 0, e = 0, amax = 0, sil = 0;
    for (let i = 0; i < n; i++) {
      const v = y[i], a = Math.abs(v);
      mu += v; sa += a; e += v * v;
      if (v < mn) mn = v; if (v > mx) mx = v; if (a > amax) amax = a; if (a < 0.01) sil++;
    }
    mu /= n;
    let m2 = 0, m3 = 0, m4 = 0;
    for (let i = 0; i < n; i++) { const d = y[i] - mu, d2 = d * d; m2 += d2; m3 += d2 * d; m4 += d2 * d2; }
    m2 /= n; m3 /= n; m4 /= n;
    const rms = Math.sqrt(e / n);
    const ord = Float64Array.from(y).sort();
    const q25 = percentil(ord, 25), q50 = percentil(ord, 50), q75 = percentil(ord, 75);
    // entropia de la energia en 20 pedazos (np.array_split)
    const trozos = 20, p = new Float64Array(trozos);
    const base = Math.floor(n / trozos), extra = n % trozos;
    let ini = 0;
    for (let j = 0; j < trozos; j++) {
      const largo = base + (j < extra ? 1 : 0);
      let s = 0; for (let i = ini; i < ini + largo; i++) s += y[i] * y[i];
      p[j] = s + 1e-12; ini += largo;
    }
    const sp = suma(p); let ent = 0;
    for (let j = 0; j < trozos; j++) { const q = p[j] / sp; ent -= q * Math.log2(q); }
    // tasa de cruces por cero como librosa (marcos de 512, salto 256, centrado con borde repetido)
    const zcr = zcrLibrosa(y, 512, 256);
    let zm = 0; for (const z of zcr) zm += z; zm /= zcr.length;
    let zv = 0; for (const z of zcr) zv += (z - zm) * (z - zm); zv = Math.sqrt(zv / zcr.length);
    return {
      t_media: mu, t_desv: Math.sqrt(m2), t_var: m2, t_min: mn, t_max: mx, t_rango: mx - mn, t_rms: rms,
      t_media_abs: sa / n, t_asimetria: m3 / Math.pow(m2, 1.5), t_curtosis: m4 / (m2 * m2) - 3,
      t_q25: q25, t_mediana: q50, t_q75: q75, t_iqr: q75 - q25, t_factor_cresta: amax / (rms + 1e-12),
      t_energia: e, t_entropia_energia: ent, t_zcr_media: zm, t_zcr_desv: zv, t_silencio: sil / n,
    };
  }

  function zcrLibrosa(y, fl, hop) {
    const pad = Math.floor(fl / 2), n = y.length;
    const yp = new Float64Array(n + 2 * pad);
    for (let i = 0; i < yp.length; i++) yp[i] = y[Math.min(n - 1, Math.max(0, i - pad))];
    const nf = 1 + Math.floor((yp.length - fl) / hop), out = [];
    const signo = (v) => (Math.abs(v) <= 1e-10 ? 0 : v) < 0;   // el cero cuenta como positivo
    for (let f = 0; f < nf; f++) {
      let c = 0;
      for (let i = 1; i < fl; i++) if (signo(yp[f * hop + i]) !== signo(yp[f * hop + i - 1])) c++;
      out.push(c / fl);
    }
    return out;
  }

  // ---------- b) atributos de la FFT ----------
  function atributosFFT(y) {
    const N = y.length, x = new Float64Array(N);
    for (let i = 0; i < N; i++) x[i] = y[i] * (0.5 - 0.5 * Math.cos(2 * Math.PI * i / (N - 1)));  // np.hanning
    const P = potenciaRfft(x), K = P.length, sP = suma(P) + 1e-12;
    const f = (k) => k * SR / N;
    let cen = 0, mean = 0, logm = 0, kmax = 0, ent = 0;
    const Pn = new Float64Array(K);
    for (let k = 0; k < K; k++) {
      Pn[k] = P[k] / sP; cen += f(k) * Pn[k]; mean += P[k]; logm += Math.log(P[k] + 1e-12);
      if (P[k] > P[kmax]) kmax = k;
      ent -= Pn[k] * Math.log2(Pn[k] + 1e-12);
    }
    let anc = 0, acum = 0, roll = -1;
    for (let k = 0; k < K; k++) {
      anc += (f(k) - cen) * (f(k) - cen) * Pn[k];
      acum += Pn[k];
      if (roll < 0 && acum >= 0.85) roll = k;
    }
    const d = {
      f_centroide: cen, f_ancho_banda: Math.sqrt(anc), f_rolloff85: f(roll < 0 ? K - 1 : roll),
      f_planitud: Math.exp(logm / K) / (mean / K + 1e-12), f_dominante: f(kmax), f_entropia: ent,
    };
    for (const [a, b] of BANDAS) {
      let s = 0; for (let k = 0; k < K; k++) if (f(k) >= a && f(k) < b) s += Pn[k];
      d[`f_banda_${a}_${b}`] = s;
    }
    return d;
  }

  // ---------- c) MFCC y chroma con los filtros de librosa ----------
  function espectrogramaPotencia(y, nfft, hop) {   // librosa.stft centrado, relleno con ceros, ventana hann periodica
    const pad = nfft / 2, n = y.length, yp = new Float64Array(n + 2 * pad);
    for (let i = 0; i < n; i++) yp[i + pad] = y[i];
    const w = new Float64Array(nfft);
    for (let i = 0; i < nfft; i++) w[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / nfft);
    const nf = 1 + Math.floor((yp.length - nfft) / hop), S = [];
    for (let f = 0; f < nf; f++) {
      const x = new Float64Array(nfft);
      for (let i = 0; i < nfft; i++) x[i] = yp[f * hop + i] * w[i];
      S.push(potenciaRfft(x));
    }
    return S;                                     // S[marco][frecuencia]
  }

  function dctOrtho(v, nCoef) {                   // scipy.fft.dct tipo II, norm="ortho"
    const N = v.length, out = new Float64Array(nCoef);
    for (let k = 0; k < nCoef; k++) {
      let s = 0;
      for (let i = 0; i < N; i++) s += v[i] * Math.cos(Math.PI * k * (2 * i + 1) / (2 * N));
      out[k] = s * Math.sqrt((k === 0 ? 1 : 2) / N);
    }
    return out;
  }

  function atributosMFCC(y, filtros) {
    // MFCC: mel de 128 bandas (n_fft 512, salto 256) -> dB (top 80) -> DCT -> 13 coeficientes
    const S = espectrogramaPotencia(y, 512, 256), mel = filtros.mel;
    const dB = S.map((col) => mel.map((fila) => {
      let s = 0; for (let k = 0; k < fila.length; k++) s += fila[k] * col[k];
      return 10 * Math.log10(Math.max(1e-10, s));
    }));
    let mx = -Infinity; for (const c of dB) for (const v of c) if (v > mx) mx = v;
    const coef = dB.map((c) => dctOrtho(c.map((v) => Math.max(v, mx - 80)), 13));
    const d = {}, T = coef.length;
    for (let i = 0; i < 13; i++) {
      let m = 0; for (let t = 0; t < T; t++) m += coef[t][i]; m /= T;
      let v = 0; for (let t = 0; t < T; t++) v += (coef[t][i] - m) ** 2;
      d[`mfcc${i + 1}_media`] = m; d[`mfcc${i + 1}_desv`] = Math.sqrt(v / T);
    }
    // chroma: n_fft 2048, salto 512, afinacion 0, cada marco dividido entre su maximo
    const S2 = espectrogramaPotencia(y, 2048, 512), ch = filtros.chroma;
    const acum = new Float64Array(12);
    for (const col of S2) {
      const raw = ch.map((fila) => { let s = 0; for (let k = 0; k < fila.length; k++) s += fila[k] * col[k]; return s; });
      const m = Math.max(...raw.map(Math.abs));
      for (let i = 0; i < 12; i++) acum[i] += m > 1e-30 ? raw[i] / m : raw[i];
    }
    for (let i = 0; i < 12; i++) d[`chroma${i + 1}`] = acum[i] / S2.length;
    return d;
  }

  // ---------- huella de audio (igual que comun.huella y p4_candidatos.similitud) ----------
  // espectrograma mel de 40 bandas en dB (top 80), sin la media de cada cuadro
  function huella(y, filtro) {
    const S = espectrogramaPotencia(y, 2048, 800);
    const dB = S.map((col) => filtro.map((fila) => {
      let s = 0; for (let k = 0; k < fila.length; k++) s += fila[k] * col[k];
      return 10 * Math.log10(Math.max(1e-10, s));
    }));
    let mx = -Infinity; for (const c of dB) for (const v of c) if (v > mx) mx = v;
    return dB.map((c) => {
      const r = c.map((v) => Math.max(v, mx - 80)), m = r.reduce((a, b) => a + b, 0) / r.length;
      return r.map((v) => v - m);
    });
  }

  // mayor similitud coseno entre la plantilla T y cualquier ventana del audio H
  function similitud(H, T) {
    const L = T.length, B = T[0].length, piso = L * B;
    let norma = 0; for (const c of T) for (const v of c) norma += v * v;
    let mejor = 0;
    for (let p = 0; p + L <= H.length; p++) {
      let num = 0, e = 0;
      for (let i = 0; i < L; i++) for (let b = 0; b < B; b++) { num += H[p + i][b] * T[i][b]; e += H[p + i][b] ** 2; }
      if (e >= piso) mejor = Math.max(mejor, num / (Math.sqrt(e * norma) + 1e-9));
    }
    return mejor;
  }

  function atributosSegmento(y, filtros) {
    return Object.assign({}, estadisticasTiempo(y), atributosFFT(y), atributosMFCC(y, filtros));
  }

  // ---------- red neuronal (MLP de scikit-learn) ----------
  function clasificar(modelo, d) {
    // un atributo indefinido (p. ej. asimetria de un bloque en silencio total, 0/0) se reemplaza por la media
    let a = modelo.atributos.map((n, i) => (Number.isFinite(d[n]) ? (d[n] - modelo.media[i]) / modelo.escala[i] : 0));
    modelo.capas.forEach((capa, j) => {
      const W = capa.W, b = capa.b, out = new Float64Array(b.length);
      for (let o = 0; o < b.length; o++) {
        let s = b[o]; for (let i = 0; i < a.length; i++) s += a[i] * W[i][o];
        out[o] = s;
      }
      if (j < modelo.capas.length - 1) for (let o = 0; o < out.length; o++) out[o] = Math.max(0, out[o]);   // ReLU
      a = out;
    });
    const mx = Math.max(...a), ex = Array.from(a, (v) => Math.exp(v - mx)), s = ex.reduce((p, q) => p + q, 0);
    return ex.map((v) => v / s);                  // softmax
  }

  const api = { atributosSegmento, clasificar, huella, similitud, SR };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else raiz.Atributos = api;
})(typeof window !== "undefined" ? window : globalThis);
