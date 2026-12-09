/* Pure game logic: no DOM, no map. Used by app.js in the browser and by the Node tests. */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.UMNGame = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  var EARTH_RADIUS_M = 6371008.8;
  var rad = function (d) { return (d * Math.PI) / 180; };

  /** Great-circle distance in meters between two [lat, lng] points. */
  function haversineM(a, b) {
    var p1 = rad(a[0]), p2 = rad(b[0]);
    var dp = p2 - p1, dl = rad(b[1] - a[1]);
    var h = Math.pow(Math.sin(dp / 2), 2) + Math.cos(p1) * Math.cos(p2) * Math.pow(Math.sin(dl / 2), 2);
    return 2 * EARTH_RADIUS_M * Math.asin(Math.min(1, Math.sqrt(h)));
  }

  /** Points for one guess: 5000 at 0 m, decaying with distance (scaleM = meters for a drop to 1/e). */
  function score(distM, scaleM) {
    var s = scaleM > 0 ? scaleM : 300;
    return Math.round(5000 * Math.exp(-distM / s));
  }

  function formatDist(m) {
    if (!isFinite(m)) return "n/a";
    if (m < 1000) return Math.round(m) + " m";
    if (m < 100000) return (m / 1000).toFixed(1) + " km";
    return Math.round(m / 1000).toLocaleString("en-US") + " km";
  }

  /** "user", "model" or "draw". Distances within tieM meters count as a draw. */
  function roundWinner(userM, modelM, tieM) {
    var tie = tieM === undefined ? 1 : tieM;
    if (Math.abs(userM - modelM) <= tie) return "draw";
    return userM < modelM ? "user" : "model";
  }

  /** Small seeded PRNG so a game can be replayed with ?seed=123. */
  function mulberry32(seed) {
    var a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      var t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function isPoint(p) {
    return Array.isArray(p) && p.length === 2 && isFinite(p[0]) && isFinite(p[1]) &&
      Math.abs(p[0]) <= 90 && Math.abs(p[1]) <= 180;
  }

  /** Rounds usable for a mode: valid truth point and a valid prediction for that mode. */
  function eligibleRounds(pool, mode) {
    return (pool || []).filter(function (r) {
      return r && typeof r.img === "string" && isPoint(r.truth) && r.pred && isPoint(r.pred[mode]);
    });
  }

  /** n distinct rounds, in random order. rng is a function returning [0, 1). */
  function pickRounds(pool, mode, n, rng) {
    var arr = eligibleRounds(pool, mode).slice();
    var rand = rng || Math.random;
    for (var i = arr.length - 1; i > 0; i--) {
      var j = Math.floor(rand() * (i + 1));
      var tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
    }
    return arr.slice(0, Math.min(n, arr.length));
  }

  /** bounds = [west, south, east, north]; padFrac widens each side by a fraction of the span. */
  function inBounds(pt, bounds, padFrac) {
    var pad = padFrac || 0;
    var dw = (bounds[2] - bounds[0]) * pad, dh = (bounds[3] - bounds[1]) * pad;
    return pt[1] >= bounds[0] - dw && pt[1] <= bounds[2] + dw &&
      pt[0] >= bounds[1] - dh && pt[0] <= bounds[3] + dh;
  }

  /** Returns a list of human-readable problems with rounds.json (empty list = fine). */
  function validateData(data) {
    var problems = [];
    if (!data || typeof data !== "object") return ["rounds.json is not an object"];
    var b = data.bounds;
    if (!Array.isArray(b) || b.length !== 4 || b.some(function (v) { return !isFinite(v); }) ||
        !(b[0] < b[2]) || !(b[1] < b[3])) {
      problems.push("bounds must be [west, south, east, north] with west < east and south < north");
    }
    if (!data.modes || typeof data.modes !== "object" || !Object.keys(data.modes).length) {
      problems.push("modes is missing or empty");
      return problems;
    }
    if (!data.pools || typeof data.pools !== "object") {
      problems.push("pools is missing");
      return problems;
    }
    Object.keys(data.modes).forEach(function (mode) {
      var m = data.modes[mode];
      if (!m.label || !m.opponent) problems.push("mode '" + mode + "' needs a label and an opponent");
      if (!Array.isArray(data.pools[m.pool])) {
        problems.push("mode '" + mode + "' uses pool '" + m.pool + "', which does not exist");
        return;
      }
      var ok = eligibleRounds(data.pools[m.pool], mode).length;
      if (ok === 0) problems.push("mode '" + mode + "' has no usable rounds in pool '" + m.pool + "'");
      var seen = {};
      data.pools[m.pool].forEach(function (r, i) {
        var tag = "pool '" + m.pool + "' round " + i + (r && r.id ? " (" + r.id + ")" : "");
        if (!r || !r.id) { problems.push(tag + ": missing id"); return; }
        if (seen[r.id]) problems.push(tag + ": duplicate id");
        seen[r.id] = true;
        if (!isPoint(r.truth)) problems.push(tag + ": bad truth [lat, lng]");
        else if (Array.isArray(b) && b.length === 4 && !inBounds(r.truth, b, 0.05)) {
          problems.push(tag + ": truth is outside the map bounds (lat/lng swapped?)");
        }
        if (!r.pred || !isPoint(r.pred[mode])) problems.push(tag + ": bad pred." + mode);
      });
    });
    return problems;
  }

  return {
    haversineM: haversineM, score: score, formatDist: formatDist, roundWinner: roundWinner,
    mulberry32: mulberry32, isPoint: isPoint, eligibleRounds: eligibleRounds,
    pickRounds: pickRounds, inBounds: inBounds, validateData: validateData
  };
});
