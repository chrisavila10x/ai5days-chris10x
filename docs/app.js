// Zero-backend renderer. Data comes from data/episodes_manifest.js (file://-safe)
// and falls back to fetching data/podcast_data.json when served over HTTP.
(function () {
  "use strict";

  function el(tag, props, children) {
    var node = document.createElement(tag);
    Object.keys(props || {}).forEach(function (key) {
      if (key === "text") node.textContent = props[key];
      else if (key === "class") node.className = props[key];
      else node.setAttribute(key, props[key]);
    });
    (children || []).forEach(function (child) { node.appendChild(child); });
    return node;
  }

  function fmtDuration(seconds) {
    var m = Math.floor(seconds / 60);
    var s = Math.round(seconds % 60);
    return m + ":" + (s < 10 ? "0" : "") + s + " min";
  }

  function renderEpisode(ep) {
    var turns = (ep.turns || []).map(function (t) {
      return el("p", { class: "turn" }, [el("b", { text: t.speaker + ": " }), document.createTextNode(t.text)]);
    });
    var audio = el("audio", { controls: "", preload: "none", src: ep.audio_rel_path });
    return el("article", { class: "card" }, [
      el("img", { src: ep.image_rel_path, alt: "Portada del episodio " + ep.episode_number + ": " + ep.title, loading: "lazy" }),
      el("div", { class: "card-body" }, [
        el("h3", { text: "Episodio " + ep.episode_number + " · " + ep.title }),
        el("p", { class: "meta", text: ep.release_date + " · " + fmtDuration(ep.duration_seconds) }),
        el("p", { text: ep.script_summary }),
        el("div", { class: "desc" }, [el("strong", { text: "Descripción gráfica: " }), document.createTextNode(ep.graphical_description)]),
        audio,
        el("details", {}, [el("summary", { text: "Ver guion completo" })].concat(turns)),
      ]),
    ]);
  }

  function render(data) {
    document.getElementById("podcast-title").textContent = data.podcast_title;
    var episodes = document.getElementById("episodes");
    episodes.textContent = "";
    data.produced_episodes.forEach(function (ep) { episodes.appendChild(renderEpisode(ep)); });

    var produced = {};
    data.produced_episodes.forEach(function (ep) { produced[ep.episode_number] = true; });
    var body = document.querySelector("#calendar tbody");
    data.calendar.forEach(function (row) {
      var tr = el("tr", produced[row.episode_number] ? { class: "produced" } : {}, [
        el("td", { text: String(row.episode_number) }),
        el("td", { text: row.release_date }),
        el("td", { text: row.title }),
        el("td", { text: row.latam_region_or_country }),
        el("td", { text: row.topic_summary }),
      ]);
      body.appendChild(tr);
    });
  }

  if (window.PODCAST_DATA) {
    render(window.PODCAST_DATA);
  } else {
    fetch("data/podcast_data.json")
      .then(function (r) { return r.json(); })
      .then(render)
      .catch(function () {
        document.getElementById("episodes").textContent = "No se pudieron cargar los datos del podcast.";
      });
  }
})();
