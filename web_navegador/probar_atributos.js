// probar_atributos.js
// Compara los atributos y las probabilidades de atributos.js con los de Python.
// uso: node probar_atributos.js
const fs = require("fs");
const path = require("path");
const A = require("./atributos.js");

const modelo = JSON.parse(fs.readFileSync(path.join(__dirname, "modelo.json"), "utf8"));
const casos = JSON.parse(fs.readFileSync(path.join(__dirname, "prueba_atributos.json"), "utf8"));
let peor = { err: 0 }, peorProb = 0, mismaClase = 0;
const t0 = Date.now();
for (const c of casos) {
  const d = A.atributosSegmento(Float32Array.from(c.y), modelo.filtros);
  for (const [k, v] of Object.entries(c.atributos)) {
    const escala = modelo.escala[modelo.atributos.indexOf(k)];
    const err = Math.abs(d[k] - v) / escala;          // error medido en desviaciones estandar
    if (err > peor.err) peor = { err, k, js: d[k], py: v, archivo: c.archivo };
  }
  const p = A.clasificar(modelo, d);
  peorProb = Math.max(peorProb, ...p.map((v, i) => Math.abs(v - c.prob[i])));
  const am = (a) => a.indexOf(Math.max(...a));
  if (am(p) === am(c.prob)) mismaClase++;
}
console.log(`ms por bloque: ${((Date.now() - t0) / casos.length).toFixed(1)}`);
console.log("mayor diferencia (en desviaciones estandar):", peor);
console.log("mayor diferencia de probabilidad:", peorProb.toExponential(2));
console.log(`misma clase en ${mismaClase} de ${casos.length} bloques`);
