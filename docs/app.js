/* Campus GeoGuessr UI. Game rules live in game.js; the data lives in data/rounds.json. */
(function () {
  "use strict";

  const G = window.UMNGame;
  const $ = (id) => document.getElementById(id);
  const params = new URLSearchParams(window.location.search);

  let data = null;   // parsed rounds.json
  let map = null;    // Leaflet map (created on first game)
  let layers = null; // layer group holding this round's markers and lines
  let state = null;  // current game

  /* ---------- small helpers ---------- */

  function showError(message) {
    const el = $("error");
    el.textContent = message;
    el.hidden = false;
  }

  function show(screenId) {
    ["screen-start", "screen-game", "screen-summary"].forEach((id) => { $(id).hidden = id !== screenId; });
    $("scoreboard").hidden = screenId === "screen-start";
  }

  const fmtPoints = (n) => n.toLocaleString("en-US");

  function pin(cls, text) {
    return L.divIcon({
      className: "pin " + cls,
      html: "<span>" + text + "</span>",
      iconSize: [26, 26],
      iconAnchor: [13, 13]
    });
  }

  function creditFor(round) {
    if (round.source === "own") return "Photo: project team.";
    if (round.source === "mapillary") return "Photo: Mapillary contributor, CC BY-SA 4.0.";
    return "";
  }

  /* ---------- loading ---------- */

  function init() {
    fetch("data/rounds.json", { cache: "no-store" })
      .then((resp) => {
        if (!resp.ok) throw new Error("HTTP " + resp.status);
        return resp.json();
      })
      .then((json) => {
        data = json;
        const problems = G.validateData(data);
        if (problems.length) {
          console.warn("rounds.json problems:\n- " + problems.join("\n- "));
        }
        if (!data.modes || !data.pools || !Array.isArray(data.bounds)) {
          showError("data/rounds.json is missing bounds, modes or pools. First problems: " + problems.slice(0, 3).join("; "));
          return;
        }
        buildStart();
        const wanted = params.get("mode");
        if (wanted && data.modes[wanted] && modeRoundCount(wanted) > 0) startGame(wanted);
      })
      .catch((err) => {
        showError(
          "Could not load data/rounds.json (" + err.message + "). If you opened index.html straight from your files, " +
          "start a local server instead: run  python3 -m http.server  inside the docs folder and open http://localhost:8000"
        );
      });
  }

  function modeRoundCount(modeKey) {
    const mode = data.modes[modeKey];
    return G.eligibleRounds(data.pools[mode.pool], modeKey).length;
  }

  function buildStart() {
    const list = $("mode-list");
    list.textContent = "";
    Object.keys(data.modes).forEach((key) => {
      const mode = data.modes[key];
      const count = modeRoundCount(key);
      const card = document.createElement("button");
      card.type = "button";
      card.className = "mode-card";
      card.disabled = count === 0;

      const title = document.createElement("h3");
      title.textContent = mode.label;
      const opp = document.createElement("div");
      opp.className = "opp";
      opp.textContent = "vs " + mode.opponent;
      const blurb = document.createElement("p");
      blurb.textContent = mode.blurb || "";
      const n = document.createElement("div");
      n.className = "count";
      n.textContent = count > 0 ? count + " photos available" : "No photos available yet";

      card.append(title, opp, blurb, n);
      card.addEventListener("click", () => startGame(key));
      list.appendChild(card);
    });
    show("screen-start");
  }

  /* ---------- map ---------- */

  function ensureMap() {
    const b = data.bounds; // [west, south, east, north]
    const campus = L.latLngBounds([[b[1], b[0]], [b[3], b[2]]]);
    if (!map) {
      map = L.map("map", { maxBoundsViscosity: 1.0 });
      const street = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
        maxZoom: 19, attribution: "&copy; OpenStreetMap contributors"
      });
      const satellite = L.tileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        { maxZoom: 19, attribution: "Tiles &copy; Esri" }
      );
      street.addTo(map);
      L.control.layers({ "Street map": street, "Satellite": satellite }, null, { position: "topright" }).addTo(map);
      layers = L.layerGroup().addTo(map);
      map.on("click", onMapClick);
    }
    const padded = campus.pad(0.25);
    map.setMaxBounds(padded);
    map.invalidateSize();
    map.setMinZoom(map.getBoundsZoom(padded));
    map.fitBounds(campus);
  }

  function onMapClick(e) {
    if (!state || state.phase !== "guess") return;
    setGuess(e.latlng);
  }

  function setGuess(latlng) {
    state.guess = [latlng.lat, latlng.lng];
    if (!state.guessMarker) {
      state.guessMarker = L.marker(latlng, { icon: pin("you", "Y"), draggable: true, keyboard: false }).addTo(layers);
      state.guessMarker.on("dragend", () => {
        const p = state.guessMarker.getLatLng();
        state.guess = [p.lat, p.lng];
      });
    } else {
      state.guessMarker.setLatLng(latlng);
    }
    $("submit").disabled = false;
    $("hint").textContent = "Drag the marker to adjust, or click elsewhere to move it.";
  }

  /* ---------- game flow ---------- */

  function startGame(modeKey) {
    const mode = data.modes[modeKey];
    const seed = parseInt(params.get("seed"), 10);
    const rng = isFinite(seed) ? G.mulberry32(seed) : Math.random;
    const rounds = G.pickRounds(data.pools[mode.pool], modeKey, data.roundsPerGame || 5, rng);
    if (!rounds.length) {
      showError("There are no usable photos for " + mode.label + " mode yet.");
      return;
    }
    $("error").hidden = true;
    state = {
      mode: modeKey, info: mode, rounds: rounds, idx: 0, phase: "guess",
      guess: null, guessMarker: null,
      youTotal: 0, modelTotal: 0, youWins: 0, modelWins: 0, draws: 0, results: []
    };
    show("screen-game");
    ensureMap();
    loadRound();
  }

  function updateScoreboard() {
    $("sb-round").textContent = "Round " + (state.idx + 1) + " / " + state.rounds.length + " · " + state.info.label;
    $("sb-you").textContent = fmtPoints(state.youTotal);
    $("sb-model").textContent = fmtPoints(state.modelTotal);
  }

  function loadRound() {
    const round = state.rounds[state.idx];
    state.phase = "guess";
    state.guess = null;
    state.guessMarker = null;
    layers.clearLayers();

    const img = $("photo");
    img.onerror = () => { $("photo-caption").textContent = "This photo failed to load."; };
    img.src = round.img;
    $("photo-caption").textContent = "Click the photo to enlarge it.";
    $("hint").textContent = "Click the map to place your guess.";
    $("submit").disabled = true;
    $("controls").hidden = false;
    $("reveal").hidden = true;

    const b = data.bounds;
    map.invalidateSize();
    map.fitBounds(L.latLngBounds([[b[1], b[0]], [b[3], b[2]]]));
    updateScoreboard();

    const upcoming = state.rounds[state.idx + 1];
    if (upcoming) { const pre = new Image(); pre.src = upcoming.img; }
  }

  function submitGuess() {
    if (!state || state.phase !== "guess" || !state.guess) return;
    const round = state.rounds[state.idx];
    const pred = round.pred[state.mode];
    const scale = data.scoreScaleM || 300;

    const dUser = G.haversineM(state.guess, round.truth);
    const dModel = G.haversineM(pred, round.truth);
    const pUser = G.score(dUser, scale);
    const pModel = G.score(dModel, scale);
    const winner = G.roundWinner(dUser, dModel);

    state.phase = "reveal";
    state.youTotal += pUser;
    state.modelTotal += pModel;
    if (winner === "user") state.youWins++;
    else if (winner === "model") state.modelWins++;
    else state.draws++;
    state.results.push({ round: round, guess: state.guess, dUser: dUser, dModel: dModel, pUser: pUser, pModel: pModel, winner: winner });

    // Map: truth, your guess, and the model's guess (if it is on the map).
    state.guessMarker.dragging.disable();
    const points = [round.truth, state.guess];
    L.marker(round.truth, { icon: pin("truth", "✓"), keyboard: false }).addTo(layers);
    L.polyline([round.truth, state.guess], { color: "#1f6feb", weight: 3, dashArray: "6 6" }).addTo(layers);
    const modelOnMap = G.inBounds(pred, data.bounds, 0.25);
    if (modelOnMap) {
      L.marker(pred, { icon: pin("model", "M"), keyboard: false }).addTo(layers);
      L.polyline([round.truth, pred], { color: "#d1242f", weight: 3, dashArray: "6 6" }).addTo(layers);
      points.push(pred);
    }
    map.fitBounds(L.latLngBounds(points).pad(0.35), { maxZoom: 18 });

    // Reveal panel.
    const banner = $("rv-banner");
    banner.className = "banner " + winner;
    banner.textContent = winner === "user" ? "You win this round!" :
      winner === "model" ? state.info.opponent + " wins this round" : "It's a draw";
    $("rv-model-name").textContent = state.info.opponent;
    $("rv-you-dist").textContent = G.formatDist(dUser);
    $("rv-you-pts").textContent = fmtPoints(pUser) + " points";
    $("rv-model-dist").textContent = G.formatDist(dModel);
    $("rv-model-pts").textContent = fmtPoints(pModel) + " points";
    const note = $("rv-note");
    note.hidden = modelOnMap;
    if (!modelOnMap) note.textContent = "The model's guess was " + G.formatDist(dModel) + " from the correct spot, which is off this map.";
    $("photo-caption").textContent = creditFor(round);
    $("next").textContent = state.idx + 1 >= state.rounds.length ? "See results" : "Next round";
    $("controls").hidden = true;
    $("reveal").hidden = false;
    updateScoreboard();
  }

  function nextStep() {
    if (!state || state.phase !== "reveal") return;
    if (state.idx + 1 >= state.rounds.length) showSummary();
    else { state.idx++; loadRound(); }
  }

  /* ---------- summary ---------- */

  function showSummary() {
    state.phase = "summary";
    const you = state.youTotal, model = state.modelTotal;
    $("sum-title").textContent = you > model ? "You win!" : you < model ? state.info.opponent + " wins" : "It's a tie";
    $("sum-sub").textContent = state.info.label + " mode · " + state.rounds.length + " rounds · you won " +
      state.youWins + ", the model won " + state.modelWins + (state.draws ? ", " + state.draws + " drawn" : "") + ".";
    $("sum-you").textContent = fmtPoints(you);
    $("sum-you-wins").textContent = state.youWins + " rounds won";
    $("sum-model-name").textContent = state.info.opponent;
    $("sum-model").textContent = fmtPoints(model);
    $("sum-model-wins").textContent = state.modelWins + " rounds won";

    const body = $("sum-rows");
    body.textContent = "";
    state.results.forEach((r, i) => {
      const tr = document.createElement("tr");
      const cells = [String(i + 1), null, G.formatDist(r.dUser) + " (" + fmtPoints(r.pUser) + ")",
        G.formatDist(r.dModel) + " (" + fmtPoints(r.pModel) + ")",
        r.winner === "user" ? "You" : r.winner === "model" ? "Model" : "Draw"];
      cells.forEach((text, c) => {
        const td = document.createElement("td");
        if (c === 1) {
          const im = document.createElement("img");
          im.src = r.round.img;
          im.alt = "Round " + (i + 1) + " photo";
          td.appendChild(im);
        } else {
          td.textContent = text;
          if (c === 4 && r.winner !== "draw") td.className = r.winner === "user" ? "win-you" : "win-model";
        }
        tr.appendChild(td);
      });
      body.appendChild(tr);
    });
    show("screen-summary");
  }

  /* ---------- lightbox and events ---------- */

  function openLightbox() {
    const src = $("photo").getAttribute("src");
    if (!src) return;
    $("lightbox-img").src = src;
    $("lightbox").hidden = false;
  }
  function closeLightbox() { $("lightbox").hidden = true; }

  function bind() {
    $("submit").addEventListener("click", submitGuess);
    $("next").addEventListener("click", nextStep);
    $("photo-btn").addEventListener("click", openLightbox);
    $("lightbox").addEventListener("click", closeLightbox);
    $("lightbox-close").addEventListener("click", closeLightbox);
    $("again").addEventListener("click", () => startGame(state.mode));
    $("change-mode").addEventListener("click", () => { state = null; show("screen-start"); });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") { closeLightbox(); return; }
      if (e.key !== "Enter" || !state || !$("lightbox").hidden) return;
      if (e.target && e.target.tagName === "BUTTON") return; // buttons handle Enter themselves
      if (state.phase === "guess") submitGuess();
      else if (state.phase === "reveal") nextStep();
    });
  }

  bind();
  init();
})();
