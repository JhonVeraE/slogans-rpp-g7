// app.js
// Pagina en tiempo real que corre en el navegador:
//   1. reproduce el streaming de RPP y lo remuestrea a 16 kHz (AudioContext)
//   2. junta bloques de 1 s, calcula los 70 atributos (atributos.js) y los clasifica con la red (modelo.json)
//   3. regla para contar: probabilidad >= UMBRAL, bloques del mismo slogan a menos de JUNTAR s
//      forman UNA aparicion, y se confirma con al menos MIN_BLOQUES bloques
//      (en Heyfit y Caja Arequipa tambien con 1 bloque de probabilidad >= UMBRAL_SOLO)
//      Mibanco y Caritas se confirman comparando el audio con el del anuncio real (huella)
//   4. muestra la linea de tiempo, las apariciones (con su audio) y las estadisticas por slogan;
//      el historial se guarda en este navegador (localStorage)
"use strict";

const URL_RADIO = "https://mdstrm.com/audio/5fab3416b5f9ef165cfab6e9/icecast.audio";
const K = 1, UMBRAL = 0.8, JUNTAR = 4, MIN_BLOQUES = 2, MAX_LINEA = 3600;
// slogans cortos (duracion mediana < 1.5 s): casi siempre caben en 1 bloque, asi que basta 1 bloque muy seguro
// (regla elegida con p12_regla_conteo.py sobre las probabilidades fuera de fold)
const CORTOS = new Set(["HEYFIT", "CAJA_AREQUIPA"]), UMBRAL_SOLO = 0.95;
// Mibanco y Caritas daban muchas falsas: se cuentan solo si el audio coincide con la huella del anuncio
// (p13_evaluacion_continua.py: las falsas quedan bajo 0.78 y las verdaderas sobre 0.9)
const CON_HUELLA = new Set(["MIBANCO", "CARITAS"]), UMBRAL_HUELLA = 0.85, ESPERA = 4;
let pendientes = [];                  // apariciones que esperan el audio que sigue para compararse
const NOMBRES = { RPP: "RPP", MINSA_DENGUE: "MINSA (dengue)", INCA_KOLA: "Inca Kola", PLUS_ENERGIA: "Plus Energía",
  CAJA_AREQUIPA: "Caja Arequipa", CAJA_ICA: "Caja Ica", CARITAS: "Cáritas", INNOVA_SCHOOLS: "Innova Schools",
  HEYFIT: "Heyfit", MIBANCO: "Mibanco", OTROS: "OTROS" };
const COLORES = { RPP: "#4c8dff", MINSA_DENGUE: "#ff7a45", INCA_KOLA: "#f5c518", PLUS_ENERGIA: "#2ecc8f",
  CAJA_AREQUIPA: "#c86dd7", CAJA_ICA: "#22c3d6", CARITAS: "#ff4f8b", INNOVA_SCHOOLS: "#b08968",
  HEYFIT: "#8c9eff", MIBANCO: "#9ccc65", OTROS: "#2a323d" };
const col = (c) => COLORES[c] || "#888";
const $ = (id) => document.getElementById(id);

let modelo = null, ctx = null, audio = null, ganancia = null, analizador = null;
let buffer = new Float32Array(0);
const reciente = [];                  // ultimos 40 s de audio [{t, y}] para guardar los clips
const linea = [];                     // [{t (ms), clase, prob}]
let pausado = false, abierta = null, bloques = 0, msLista = [], inicioSesion = null, ultimoNuevo = null;
let historial = JSON.parse(localStorage.getItem("rpp_apariciones") || "[]");
const clips = {};                     // audio de las apariciones de esta sesion (no cabe en localStorage)

const hora = (d) => new Date(d).toLocaleTimeString("es-PE", { hour12: false, timeZone: "America/Lima" });
const fecha = (d) => new Date(d).toLocaleString("sv-SE", { timeZone: "America/Lima" }).replace("T", " ");

// ------------------------------------------------------------------ inicio
async function cargarModelo() {
  modelo = await (await fetch("modelo.json")).json();
  const capas = modelo.capas.slice(0, -1).map((c) => c.b.length).join(" · ");
  $("modeloInfo").textContent = `Modelo: red neuronal MLP (${modelo.atributos.length} → ${capas} → ${modelo.clases.length}) · bloques de 1 s · umbral ${UMBRAL}`;
  $("estado").textContent = "Modelo listo. Pulsa \u25B6 para escuchar RPP y analizar en vivo.";
}

async function iniciar() {
  $("btnIniciar").disabled = true;
  $("estado").textContent = "Conectando con la radio…";
  ctx = new AudioContext({ sampleRate: 16000 });
  audio = new Audio();
  audio.crossOrigin = "anonymous";
  audio.src = URL_RADIO + "?t=" + Date.now();
  const fuente = ctx.createMediaElementSource(audio);
  ganancia = ctx.createGain();
  ganancia.gain.value = parseFloat($("volumen").value);
  analizador = ctx.createAnalyser();
  analizador.fftSize = 512; analizador.smoothingTimeConstant = 0.75;
  // AudioWorklet: copia las muestras (ya a 16 kHz) al hilo principal
  const codigo = `class Copiar extends AudioWorkletProcessor{process(e){const c=e[0][0];if(c)this.port.postMessage(c.slice(0));return true}}registerProcessor("copiar",Copiar)`;
  await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([codigo], { type: "application/javascript" })));
  const nodo = new AudioWorkletNode(ctx, "copiar");
  nodo.port.onmessage = (e) => recibir(e.data);
  fuente.connect(nodo);
  fuente.connect(analizador);
  fuente.connect(ganancia).connect(ctx.destination);
  audio.addEventListener("playing", () => enVivo(true));
  audio.addEventListener("waiting", () => { $("conex").textContent = "Cargando…"; });
  audio.addEventListener("error", reconectar);
  audio.addEventListener("ended", reconectar);
  await audio.play();
  inicioSesion = Date.now();
  $("repTitulo").textContent = "Escuchando RPP en vivo";
  $("estado").textContent = "Deja esta pestaña abierta: el análisis sigue mientras esté abierta.";
  $("btnIniciar").disabled = false;
  $("btnIniciar").onclick = pausar;
  iconoBoton();
  requestAnimationFrame(dibujarEspectro);
}

const ICONO_PLAY = `<svg viewBox="0 0 24 24" fill="#fff"><path d="M8 5.5v13a1 1 0 0 0 1.5.86l11-6.5a1 1 0 0 0 0-1.72l-11-6.5A1 1 0 0 0 8 5.5z"/></svg>`;
const ICONO_PAUSA = `<svg viewBox="0 0 24 24" fill="#fff"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>`;
function iconoBoton() { $("btnIniciar").innerHTML = pausado ? ICONO_PLAY : ICONO_PAUSA; }

function pausar() {                  // pausa: deja de escuchar y de analizar (cierra la aparicion abierta)
  pausado = !pausado;
  if (pausado) {
    audio.pause(); buffer = new Float32Array(0);
    if (abierta) { cerrar(abierta); abierta = null; }
    revisarPendientes(Date.now(), true);
    $("insignia").className = "insignia"; $("conex").textContent = "En pausa";
    $("repTitulo").textContent = "En pausa"; $("estado").textContent = "Pulsa \u25B6 para seguir escuchando y analizando.";
  } else {
    audio.src = URL_RADIO + "?t=" + Date.now(); audio.play().catch(() => {});   // vuelve al directo
    $("repTitulo").textContent = "Escuchando RPP en vivo";
    $("estado").textContent = "Deja esta pestaña abierta: el análisis sigue mientras esté abierta.";
  }
  iconoBoton();
}

function enVivo(si) {
  $("insignia").className = "insignia" + (si ? " vivo" : "");
  $("conex").textContent = si ? "En vivo" : "Reconectando…";
}

function reconectar() {
  if (pausado) return;
  enVivo(false);
  setTimeout(() => { audio.src = URL_RADIO + "?t=" + Date.now(); audio.play().catch(() => {}); }, 3000);
}

// ------------------------------------------------------------------ analisis
function recibir(trozo) {
  if (pausado) return;
  const n = new Float32Array(buffer.length + trozo.length);
  n.set(buffer); n.set(trozo, buffer.length); buffer = n;
  while (buffer.length >= 16000 * K) {
    const y = buffer.slice(0, 16000 * K);
    buffer = buffer.slice(16000 * K);
    procesarBloque(y);
  }
}

function procesarBloque(y) {
  const t0 = performance.now();
  const d = Atributos.atributosSegmento(y, modelo.filtros);
  const p = Atributos.clasificar(modelo, d);
  msLista.push(performance.now() - t0); if (msLista.length > 100) msLista.shift();
  const orden = p.map((v, i) => [modelo.clases[i], v]).sort((a, b) => b[1] - a[1]);
  let [clase, prob] = orden[0];
  if (clase !== "OTROS" && prob < UMBRAL) clase = "OTROS";
  const ahora = Date.now();
  bloques++;
  reciente.push({ t: ahora, y }); if (reciente.length > 40) reciente.shift();
  linea.push({ t: ahora, clase, prob: orden[0][1], top: orden[0][0] }); if (linea.length > MAX_LINEA) linea.shift();
  registrar(clase, prob, ahora);
  revisarPendientes(ahora);
  dibujarAhora(clase, orden);
  dibujarLinea();
}

function registrar(clase, prob, ahora) {
  if (clase !== "OTROS") {
    if (abierta && abierta.clase === clase && (ahora - abierta.fin) / 1000 <= JUNTAR) {
      abierta.fin = ahora; abierta.bloques++; abierta.probs.push(prob);
    } else {
      if (abierta) cerrar(abierta);
      abierta = { clase, ini: ahora, fin: ahora, bloques: 1, probs: [prob] };
    }
  } else if (abierta && (ahora - abierta.fin) / 1000 > JUNTAR) {
    cerrar(abierta); abierta = null;
  }
  const e = $("probable");
  if (abierta) {
    e.style.display = "block";
    e.innerHTML = `<span class="chip" style="background:${col(abierta.clase)}"></span>Posible <b>${NOMBRES[abierta.clase]}</b> en curso · ${abierta.bloques} bloque(s)`;
  } else e.style.display = "none";
}

function confirmada(a) {
  return a.bloques >= MIN_BLOQUES || (CORTOS.has(a.clase) && Math.max(...a.probs) >= UMBRAL_SOLO);
}

function revisarPendientes(ahora, yaMismo = false) {
  const listas = pendientes.filter((a) => yaMismo || (ahora - a.fin) / 1000 >= ESPERA);
  pendientes = pendientes.filter((a) => !listas.includes(a));
  listas.forEach(guardar);
}

// compara el audio alrededor de la aparicion (desde 4 s antes hasta 4 s despues) con la plantilla
function coincideHuella(a) {
  const trozos = reciente.filter((r) => r.t >= a.ini - 4000 && r.t <= a.fin + ESPERA * 1000).map((r) => r.y);
  if (!trozos.length) return false;
  const y = new Float32Array(trozos.reduce((s, t) => s + t.length, 0));
  let o = 0; for (const t of trozos) { y.set(t, o); o += t.length; }
  const H = Atributos.huella(y, modelo.huella.filtro);
  return Atributos.similitud(H, modelo.huella.plantillas[a.clase]) >= UMBRAL_HUELLA;
}

function cerrar(a) {
  if (CON_HUELLA.has(a.clase)) pendientes.push(a);
  else if (confirmada(a)) guardar(a);
}

function guardar(a) {
  if (CON_HUELLA.has(a.clase) && !coincideHuella(a)) return;
  const id = a.ini + "_" + a.clase;
  const trozos = reciente.filter((r) => r.t >= a.ini - 2000 && r.t <= a.fin + 1000).map((r) => r.y);
  if (trozos.length) clips[id] = URL.createObjectURL(wav(trozos));
  historial.push({ id, slogan: a.clase, inicio: fecha(a.ini), fin: hora(a.fin),
    duracion: +((a.fin - a.ini) / 1000 + K).toFixed(1), prob: +(a.probs.reduce((x, y) => x + y) / a.probs.length).toFixed(3),
    bloques: a.bloques });
  localStorage.setItem("rpp_apariciones", JSON.stringify(historial.slice(-500)));
  ultimoNuevo = id;
  dibujarTablas();
}

function wav(trozos) {               // arma un WAV de 16 bits a 16 kHz
  const n = trozos.reduce((s, t) => s + t.length, 0), b = new DataView(new ArrayBuffer(44 + 2 * n));
  const txt = (o, s) => [...s].forEach((c, i) => b.setUint8(o + i, c.charCodeAt(0)));
  txt(0, "RIFF"); b.setUint32(4, 36 + 2 * n, true); txt(8, "WAVEfmt "); b.setUint32(16, 16, true);
  b.setUint16(20, 1, true); b.setUint16(22, 1, true); b.setUint32(24, 16000, true); b.setUint32(28, 32000, true);
  b.setUint16(32, 2, true); b.setUint16(34, 16, true); txt(36, "data"); b.setUint32(40, 2 * n, true);
  let o = 44; for (const t of trozos) for (const v of t) { b.setInt16(o, Math.max(-1, Math.min(1, v)) * 32767, true); o += 2; }
  return new Blob([b], { type: "audio/wav" });
}

// ------------------------------------------------------------------ dibujo
function lienzo(c) {                 // ajusta el canvas a la resolucion de la pantalla
  const r = window.devicePixelRatio || 1, w = c.clientWidth, h = c.clientHeight;
  if (c.width !== Math.round(w * r) || c.height !== Math.round(h * r)) { c.width = Math.round(w * r); c.height = Math.round(h * r); }
  const g = c.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0);
  return [g, w, h];
}

function dibujarEspectro() {
  const [g, w, h] = lienzo($("espectro"));
  const datos = new Uint8Array(analizador.frequencyBinCount);
  analizador.getByteFrequencyData(datos);
  g.clearRect(0, 0, w, h);
  const n = 64, paso = Math.floor(datos.length * 0.8 / n), ancho = w / n;
  const actual = linea.length ? linea[linea.length - 1].clase : "OTROS";
  const color = actual !== "OTROS" ? col(actual) : "#e30613";
  for (let i = 0; i < n; i++) {
    let s = 0; for (let j = 0; j < paso; j++) s += datos[i * paso + j];
    const v = s / paso / 255, alto = Math.max(2, v * (h - 10));
    g.fillStyle = color; g.globalAlpha = 0.35 + 0.65 * v;
    g.beginPath(); g.roundRect(i * ancho + 1.5, h - alto - 5, ancho - 3, alto, 3); g.fill();
  }
  g.globalAlpha = 1;
  requestAnimationFrame(dibujarEspectro);
}

function dibujarAhora(clase, orden) {
  const e = $("ahora");
  e.textContent = NOMBRES[clase]; e.style.color = clase !== "OTROS" ? col(clase) : "var(--texto)";
  $("ahoraSub").textContent = clase === "OTROS" ? "Programa, noticias u otro anuncio" : `Slogan detectado con ${(orden[0][1] * 100).toFixed(0)} % de probabilidad`;
  $("probs").innerHTML = orden.slice(0, 5).map(([c, v]) =>
    `<div class="prob"><span class="n"><span class="chip" style="background:${c === "OTROS" ? "#5d6976" : col(c)}"></span>${NOMBRES[c]}</span>
     <span class="pista"><i style="width:${(v * 100).toFixed(1)}%;background:${c === "OTROS" ? "#5d6976" : col(c)}"></i></span>
     <span class="v mono">${(v * 100).toFixed(0)}%</span></div>`).join("");
  $("k_bloques").textContent = bloques.toLocaleString("es-PE");
  $("k_ms").textContent = (msLista.reduce((a, b) => a + b, 0) / msLista.length).toFixed(0);
  $("k_min").textContent = Math.floor((Date.now() - inicioSesion) / 60000);
}

function ventana() {
  const n = Math.round(parseInt($("minutos").value) * 60 / K);
  return [n, linea.slice(-n)];
}

function dibujarLinea() {
  const [g, w, h] = lienzo($("linea"));
  const [n, datos] = ventana();
  g.clearRect(0, 0, w, h);
  const a = w / n;
  datos.forEach((b, i) => {
    const x = w - (datos.length - i) * a;
    if (b.clase === "OTROS") { g.fillStyle = "#2a323d"; g.fillRect(x, h * 0.3, Math.max(a, 1), h * 0.4); }
    else { g.fillStyle = col(b.clase); g.fillRect(x, 4, Math.max(a, 1.5), h - 8); }
  });
  $("ejeIni").textContent = datos.length ? hora(datos[0].t) : "—";
  $("ejeFin").textContent = datos.length ? hora(datos[datos.length - 1].t) : "ahora";
}

function tipLinea(ev) {
  const c = $("linea"), r = c.getBoundingClientRect(), [n, datos] = ventana();
  const i = datos.length - Math.ceil((r.width - (ev.clientX - r.left)) / (r.width / n));
  const tip = $("tip");
  if (i < 0 || i >= datos.length) { tip.style.display = "none"; return; }
  const b = datos[i];
  tip.innerHTML = `<b>${hora(b.t)}</b> · ${NOMBRES[b.clase]}<br><span style="color:#8b98a5">más probable: ${NOMBRES[b.top]} ${(b.prob * 100).toFixed(0)} %</span>`;
  tip.style.display = "block"; tip.style.left = ev.clientX + 12 + "px"; tip.style.top = ev.clientY + 12 + "px";
}

function dibujarTablas() {
  const veces = {}, seg = {};
  for (const a of historial) { veces[a.slogan] = (veces[a.slogan] || 0) + 1; seg[a.slogan] = (seg[a.slogan] || 0) + a.duracion; }
  const max = Math.max(1, ...Object.values(veces));
  const mmss = (s) => Math.floor(s / 60) + ":" + String(Math.round(s % 60)).padStart(2, "0");
  const orden = Object.keys(NOMBRES).filter((c) => c !== "OTROS").sort((a, b) => (veces[b] || 0) - (veces[a] || 0));
  $("tabla").innerHTML = orden.map((c) => {
    const v = veces[c] || 0;
    return `<tr class="${v ? "" : "cero"}"><td><span class="chip" style="background:${col(c)}"></span>${NOMBRES[c]}</td><td class="num mono">${v}</td>
     <td class="num mono">${mmss(seg[c] || 0)}</td><td>${v ? `<div class="barra" style="width:${100 * v / max}%;background:${col(c)}"></div>` : ""}</td></tr>`;
  }).join("");
  $("desde").textContent = historial.length ? "desde " + historial[0].inicio.slice(0, 16) : "";
  $("k_apar").textContent = historial.length;
  $("sinapar").style.display = historial.length ? "none" : "block";
  $("apar").innerHTML = historial.slice().reverse().slice(0, 200).map((a) =>
    `<tr class="${a.id === ultimoNuevo ? "nuevo" : ""}"><td><span class="chip" style="background:${col(a.slogan)}"></span>${NOMBRES[a.slogan]}</td>
     <td class="mono">${a.inicio}</td><td class="mono">${a.fin}</td>
     <td class="num mono">${a.duracion} s</td><td class="num mono">${(a.prob * 100).toFixed(0)} %</td><td class="num mono">${a.bloques}</td>
     <td>${clips[a.id] ? `<audio controls preload="none" src="${clips[a.id]}"></audio>` : `<span class="cero">sesión anterior</span>`}</td></tr>`).join("");
}

function descargarCSV() {
  const filas = [["slogan", "inicio", "fin", "duracion_s", "prob_media", "bloques"]]
    .concat(historial.map((a) => [a.slogan, a.inicio, a.fin, a.duracion, a.prob, a.bloques]));
  const url = URL.createObjectURL(new Blob([filas.map((f) => f.join(",")).join("\n")], { type: "text/csv" }));
  const a = document.createElement("a"); a.href = url; a.download = "apariciones_rpp.csv"; a.click();
}

function reiniciar() {
  if (!confirm("¿Borrar el historial de apariciones guardado en este navegador?")) return;
  historial = []; localStorage.removeItem("rpp_apariciones"); dibujarTablas();
}

window.addEventListener("load", () => {
  $("ley").innerHTML = Object.keys(NOMBRES).map((c) =>
    `<span><span class="chip" style="background:${c === "OTROS" ? "#5d6976" : col(c)}"></span>${NOMBRES[c]}</span>`).join("");
  $("btnIniciar").onclick = () => iniciar().catch((e) => {
    $("estado").textContent = "No se pudo iniciar: " + e.message; $("btnIniciar").disabled = false; });
  $("volumen").oninput = (e) => { if (ganancia) ganancia.gain.value = parseFloat(e.target.value); };
  $("btnCsv").onclick = descargarCSV;
  $("btnReiniciar").onclick = reiniciar;
  $("minutos").onchange = dibujarLinea;
  $("linea").addEventListener("mousemove", tipLinea);
  $("linea").addEventListener("mouseleave", () => { $("tip").style.display = "none"; });
  window.addEventListener("resize", dibujarLinea);
  const tic = () => { $("reloj").innerHTML = hora(Date.now()) + "<small>Lima</small>"; };
  tic(); setInterval(tic, 1000);
  dibujarTablas(); dibujarLinea();
  cargarModelo();
});
