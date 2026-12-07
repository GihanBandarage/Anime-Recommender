"use strict";

const searchForm = document.querySelector("#search-form");
if (searchForm) {
  searchForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const input = searchForm.elements.username;
    input.value = input.value.trim();
    if (searchForm.reportValidity()) {
      window.location.assign(
        `/results.html?${new URLSearchParams({ username: input.value })}`,
      );
    }
  });
}

if (document.body.dataset.page === "results") {
  const username = (
    new URLSearchParams(location.search).get("username") || ""
  ).trim();
  const list = document.querySelector("#recommendations");
  const status = document.querySelector("#status");
  const retry = document.querySelector("#retry");
  const summary = document.querySelector("#profile-summary");
  let controller;

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function externalLink(url, className, text) {
    const link = element("a", className, text);
    link.href = url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    return link;
  }

  function card(anime, index) {
    const item = element("li", "anime-card");
    // Build markup with textContent: external metadata must never become HTML.
    const url = `https://myanimelist.net/anime/${Number(anime.anime_id)}`;
    const poster = externalLink(url, "poster-link");
    poster.setAttribute("aria-label", `View ${anime.title} on MyAnimeList`);
    poster.append(element("span", "poster-fallback", "Poster unavailable"));
    const imageUrl = anime.main_picture?.large || anime.main_picture?.medium;
    if (imageUrl) {
      try {
        const parsed = new URL(imageUrl);
        if (parsed.protocol === "https:") {
          const image = element("img");
          image.src = parsed.href;
          image.alt = "";
          image.loading = index < 5 ? "eager" : "lazy";
          image.addEventListener("error", () => image.remove(), { once: true });
          poster.append(image);
        }
      } catch {
        /* Keep the local fallback for invalid image URLs. */
      }
    }
    const info = element("div", "anime-info");
    const heading = element("h2", "anime-title");
    heading.append(externalLink(url, "", anime.title || "Untitled anime"));
    info.append(heading);
    const meta = element("div", "anime-meta");
    const mediaType = (anime.media_type || "Anime").replaceAll("_", " ");
    const format =
      mediaType === "tv"
        ? "TV"
        : mediaType.charAt(0).toUpperCase() + mediaType.slice(1);
    meta.append(
      element(
        "span",
        "anime-type",
        [format, anime.start_date?.slice(0, 4)].filter(Boolean).join(" · "),
      ),
    );
    if (anime.score != null) {
      const score = element("span", "match-score");
      score.append(
        element("span", "sr-only", "Estimated personal score: "),
        document.createTextNode(`${Number(anime.score).toFixed(1)}/10`),
      );
      meta.append(score);
    }
    info.append(meta);
    const details = element("details", "anime-details");
    details.append(
      element("summary", "", "Why this pick?"),
      element("p", "", anime.reason),
    );
    const extra = [];
    if (anime.num_episodes)
      extra.push(
        `${anime.num_episodes} ${anime.num_episodes === 1 ? "episode" : "episodes"}`,
      );
    if (anime.genres?.length)
      extra.push(
        anime.genres
          .slice(0, 2)
          .map((genre) => genre.name)
          .join(", "),
      );
    if (extra.length)
      details.append(element("p", "detail-meta", extra.join(" · ")));
    if (anime.mean != null)
      details.append(
        element(
          "p",
          "detail-meta",
          `${anime.metadata_source === "dataset" ? "Historical dataset average" : "MAL average"}: ${Number(anime.mean).toFixed(2)}/10`,
        ),
      );
    if (anime.synopsis) details.append(element("p", "", anime.synopsis));
    details.append(externalLink(url, "mal-link", "View on MyAnimeList"));
    info.append(details);
    item.append(poster, info);
    return item;
  }

  function showStatus(title, message, canRetry = false) {
    status.hidden = false;
    status.querySelector(".spinner").hidden = true;
    document.querySelector("#status-title").textContent = title;
    document.querySelector("#status-message").textContent = message;
    retry.hidden = !canRetry;
    list.setAttribute("aria-busy", "false");
  }

  async function load() {
    if (!/^[A-Za-z0-9_-]{2,16}$/.test(username)) {
      summary.textContent = "Start with your public MyAnimeList profile.";
      showStatus(
        "We need a username first",
        "Use “Change profile” above to enter a valid MAL username.",
      );
      return;
    }
    controller?.abort();
    controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 120000);
    summary.textContent = `Finding recommendations for ${username}.`;
    document.title = `For ${username} — Anime recommender`;
    document.querySelector("#results-title").textContent = `For ${username}`;
    const headerUsername = document.querySelector("#header-username");
    headerUsername.textContent = username;
    headerUsername.hidden = false;
    list.replaceChildren();
    list.setAttribute("aria-busy", "true");
    status.hidden = false;
    status.querySelector(".spinner").hidden = false;
    document.querySelector("#status-title").textContent =
      "Finding recommendations";
    document.querySelector("#status-message").textContent =
      "Comparing your ratings with viewers in the dataset. The first search can take a minute.";
    retry.hidden = true;
    document.querySelector("#result-info").hidden = true;
    document.querySelector("#notice").hidden = true;
    try {
      const response = await fetch(
        `/api/recommendations?${new URLSearchParams({ username })}`,
        { signal: controller.signal },
      );
      let data;
      try {
        data = await response.json();
      } catch {
        throw new Error(
          "The server returned an unreadable response. Please try again.",
        );
      }
      if (!response.ok || data.error)
        throw new Error(
          data.message || "Could not load recommendations. Please try again.",
        );
      const recommendations = data.recommendations || [];
      summary.textContent = `${recommendations.length} recommendations · Based on ${data.profile?.rated ?? 0} ratings · ${data.profile?.total ?? 0} titles already on your list excluded`;
      if (data.profile?.source === "local_snapshot") {
        const date = data.profile.fetched_at
          ? new Date(data.profile.fetched_at).toLocaleDateString(undefined, {
              day: "numeric",
              month: "short",
              year: "numeric",
            })
          : "date unavailable";
        document.querySelector("#profile-source").textContent =
          `Local profile snapshot · ${date}`;
      } else if (data.profile?.source === "live_mal") {
        document.querySelector("#profile-source").textContent = "Live MyAnimeList profile";
      }
      if (!recommendations.length) {
        showStatus(
          "No matches yet",
          data.message ||
            "No unseen matches yet. Rate more shows on MAL and try again.",
        );
        return;
      }
      list.append(...recommendations.map(card));
      status.hidden = true;
      document.querySelector("#result-info").hidden = false;
      if (data.warnings?.length) {
        const notice = document.querySelector("#notice");
        notice.textContent = data.warnings.join(" ");
        notice.hidden = false;
      }
    } catch (error) {
      showStatus(
        "Could not load recommendations",
        error.name === "AbortError"
          ? "This is taking longer than expected. Give it a moment and try again."
          : error.message || "Check your connection and try again.",
        true,
      );
    } finally {
      clearTimeout(timeout);
      list.setAttribute("aria-busy", "false");
    }
  }
  retry.addEventListener("click", load);
  load();
}
