// Pagina de etiquetado del grupo. Habla con Supabase solo por funciones (RPC) que piden el codigo.
(function () {
  const CFG = window.ETQ_CONFIG;
  const $ = (id) => document.getElementById(id);
  const estado = { nombre: "", codigo: "", frag: null, etiqueta: null, ini: null, fin: null, abierto: 0 };

  // ---------- utilidades ----------
  async function rpc(fn, args) {
    const r = await fetch(`${CFG.supabaseUrl}/rest/v1/rpc/${fn}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", apikey: CFG.supabaseAnonKey,
                 Authorization: `Bearer ${CFG.supabaseAnonKey}` },
      body: JSON.stringify(args),
    });
    const txt = await r.text();
    const datos = txt ? JSON.parse(txt) : null;
    if (!r.ok) throw new Error((datos && (datos.message || datos.error)) || "Error del servidor");
    return datos;
  }
  function aviso(msg, error) {
    const a = $("aviso");
    a.textContent = msg;
    a.className = "aviso" + (error ? " error" : "");
  }
  function relojTick() {
    $("reloj").textContent = new Date().toLocaleTimeString("es-PE", { hour12: false });
  }
  setInterval(relojTick, 1000); relojTick();

  // ---------- entrar ----------
  async function entrar(nombre, codigo, silencioso) {
    try {
      const r = await rpc("etq_entrar", { p_nombre: nombre, p_codigo: codigo });
      estado.nombre = r.nombre; estado.codigo = codigo;
      localStorage.setItem("etq_nombre", r.nombre);
      localStorage.setItem("etq_codigo", codigo);
      $("vistaEntrar").classList.add("oculto");
      $("vistaAvance").classList.remove("oculto");
      $("vistaFragmento").classList.remove("oculto");
      $("quien").textContent = r.nombre;
      actualizarAvance(); setInterval(actualizarAvance, 4000);
      pedirFragmento();
    } catch (e) {
      if (!silencioso) aviso(e.message, true);
      localStorage.removeItem("etq_codigo");
    }
  }
  $("btnEntrar").onclick = () => entrar($("nombre").value, $("codigo").value);
  $("codigo").addEventListener("keydown", (e) => { if (e.key === "Enter") $("btnEntrar").click(); });
  const n0 = localStorage.getItem("etq_nombre"), c0 = localStorage.getItem("etq_codigo");
  if (n0) $("nombre").value = n0;
  if (n0 && c0) entrar(n0, c0, true);

  // ---------- avance ----------
  async function actualizarAvance() {
    try {
      const a = await rpc("etq_avance", { p_codigo: estado.codigo });
      const pend = Math.max(0, a.tareas - a.hechas);
      $("nHechas").textContent = a.hechas.toLocaleString("es-PE");
      $("nPend").textContent = pend.toLocaleString("es-PE");
      const p = a.tareas ? (100 * a.hechas / a.tareas) : 0;
      $("nPorc").textContent = p.toFixed(1) + "%";
      $("barraLlena").style.width = p + "%";
      $("porPersona").textContent = [`${a.fragmentos} fragmentos`]
        .concat(a.personas.map((x) => `${x.nombre}: ${x.n}`), ["se actualiza cada 4 s"]).join(" · ");
      $("estadoLinea").textContent = "En línea";
    } catch (e) { $("estadoLinea").textContent = "Sin conexión"; }
  }

  // ---------- fragmento ----------
  function dibujarOpciones() {
    const cont = $("opciones"); cont.innerHTML = "";
    window.ETQ_OPCIONES.forEach((o, i) => {
      const b = document.createElement("button");
      b.className = o.especial ? "especial" : "";
      const atajo = i < 9 ? ` <kbd>${i + 1}</kbd>` : (o.clave === "OTROS" ? " <kbd>O</kbd>" : "");
      b.innerHTML = `${o.nombre}${atajo}<small>${o.frase}</small>`;
      b.onclick = () => elegir(o.clave, b);
      b.dataset.clave = o.clave;
      cont.appendChild(b);
    });
  }
  function elegir(clave, boton) {
    estado.etiqueta = clave;
    document.querySelectorAll("#opciones button").forEach((x) => x.classList.toggle("elegida", x === boton));
    $("btnConfirmar").disabled = false;
  }
  function pintarZona() {
    const z = $("zonaSlogan"), d = $("audio").duration || (estado.frag && estado.frag.duracion) || 1;
    if (estado.ini == null) { z.style.display = "none"; $("marcaTxt").textContent = "sin marcar"; return; }
    const fin = estado.fin == null ? estado.ini : estado.fin;
    z.style.display = "block";
    z.style.left = (100 * estado.ini / d) + "%";
    z.style.width = (100 * Math.max(0, fin - estado.ini) / d) + "%";
    $("marcaTxt").textContent = `slogan: ${estado.ini.toFixed(2)} s → ${estado.fin == null ? "?" : estado.fin.toFixed(2) + " s"}`;
  }
  async function pedirFragmento() {
    try {
      const f = await rpc("etq_siguiente", { p_nombre: estado.nombre, p_codigo: estado.codigo });
      estado.frag = f; estado.etiqueta = null; estado.ini = null; estado.fin = null;
      $("chkVersion").checked = false;
      $("btnConfirmar").disabled = true;
      if (!f) {
        $("conFragmento").classList.add("oculto"); $("sinFragmento").classList.remove("oculto");
        $("fragId").textContent = ""; return;
      }
      $("sinFragmento").classList.add("oculto"); $("conFragmento").classList.remove("oculto");
      $("fragId").textContent = f.id;
      $("audio").src = `clips/${f.id}.mp3`;
      $("imgEspectro").src = `clips/${f.id}.jpg`;
      $("texto").textContent = f.texto || "(sin voz reconocida)";
      dibujarOpciones(); pintarZona();
      estado.abierto = performance.now();
    } catch (e) { aviso(e.message, true); }
  }
  $("btnPedir").onclick = pedirFragmento;

  async function confirmar() {
    if (!estado.frag || !estado.etiqueta) return;
    const especial = ["OTROS", "NO_SEGURO"].includes(estado.etiqueta);
    if (!especial && (estado.ini == null || estado.fin == null || estado.fin <= estado.ini)) {
      if (!confirm("No marcaste inicio y fin del slogan. ¿Guardar igual?")) return;
    }
    let etq = estado.etiqueta;
    if (!especial && $("chkVersion").checked) etq += "_V2";
    $("btnConfirmar").disabled = true;
    try {
      const r = await rpc("etq_guardar", {
        p_nombre: estado.nombre, p_codigo: estado.codigo, p_id: estado.frag.id, p_etiqueta: etq,
        p_ini: especial ? null : estado.ini, p_fin: especial ? null : estado.fin,
        p_seg: (performance.now() - estado.abierto) / 1000,
      });
      aviso(`Guardado: ${r.guardado} como ${etq} (${r.hora}).`);
      actualizarAvance(); pedirFragmento();
    } catch (e) { aviso(e.message, true); $("btnConfirmar").disabled = false; }
  }
  $("btnConfirmar").onclick = confirmar;

  // marcar inicio / fin con el tiempo actual del audio
  $("btnIni").onclick = () => { estado.ini = $("audio").currentTime; if (estado.fin != null && estado.fin <= estado.ini) estado.fin = null; pintarZona(); };
  $("btnFin").onclick = () => { estado.fin = $("audio").currentTime; pintarZona(); };

  // cabezal sobre el espectrograma y clic para saltar
  function moverCabezal() {
    const a = $("audio");
    if (a.duration) $("cabezal").style.left = (100 * a.currentTime / a.duration) + "%";
    requestAnimationFrame(moverCabezal);
  }
  requestAnimationFrame(moverCabezal);
  $("espectro").onclick = (e) => {
    const a = $("audio"), r = e.currentTarget.getBoundingClientRect();
    if (a.duration) { a.currentTime = a.duration * (e.clientX - r.left) / r.width; a.play(); }
  };

  // atajos de teclado
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || !estado.frag) return;
    const k = e.key.toLowerCase();
    if (k === "i") $("btnIni").click();
    else if (k === "f") $("btnFin").click();
    else if (k === " ") { e.preventDefault(); const a = $("audio"); a.paused ? a.play() : a.pause(); }
    else if (k === "enter") confirmar();
    else if (k === "o") document.querySelector('#opciones button[data-clave="OTROS"]').click();
    else if (/^[1-9]$/.test(k)) { const b = document.querySelectorAll("#opciones button")[+k - 1]; if (b) b.click(); }
  });
})();
