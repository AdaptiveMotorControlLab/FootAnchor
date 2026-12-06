(() => {
  const plot = document.getElementById("trajectory-plot");
  const sequence = document.getElementById("trajectory-sequence");
  const scrubber = document.getElementById("trajectory-frame");
  const playback = document.getElementById("trajectory-play");
  const speed = document.getElementById("trajectory-speed");
  const readout = document.getElementById("trajectory-frame-label");
  const checkboxes = Array.from(document.querySelectorAll("[data-trajectory-method]"));
  const colors = { gt: "#8A8D93", onlinehmr: "#56B4E9", footanchor: "#FFAA33" };
  const methods = Object.keys(colors);
  const svgNamespace = "http://www.w3.org/2000/svg";

  function element(name, attributes, content) {
    const node = document.createElementNS(svgNamespace, name);
    for (const [key, value] of Object.entries(attributes)) {
      node.setAttribute(key, value);
    }
    if (content !== undefined) node.textContent = content;
    return node;
  }

  function draw() {
    const data = window.footAnchorPaths[sequence.value];
    const measuredWidth = plot.getBoundingClientRect().width;
    const width = measuredWidth < 540 ? 480 : 800;
    const height = measuredWidth < 540 ? 330 : 420;
    plot.setAttribute("viewBox", "0 0 " + width + " " + height);
    const index = Number(scrubber.value);
    const frame = data.frames[index];
    const last = data.frames[data.frames.length - 1];
    const label = "Frame " + frame.toLocaleString("en-US") + " / " + last.toLocaleString("en-US");
    readout.textContent = label;
    scrubber.setAttribute("aria-valuetext", label);
    const visible = checkboxes.filter(box => box.checked).map(box => box.dataset.trajectoryMethod);
    const breaks = new Set(data.breaks);
    const points = methods.flatMap(method => data[method]);
    // Use the full sequence bounds, so scrubbing or hiding a path never moves the camera.
    const xValues = points.map(point => point[0]);
    const yValues = points.map(point => point[1]);
    const xMin = Math.min(...xValues);
    const xMax = Math.max(...xValues);
    const yMin = Math.min(...yValues);
    const yMax = Math.max(...yValues);
    const margin = width < 540 ? 40 : 110;
    const scale = Math.min((width - margin) / (xMax - xMin), (height - 96) / (yMax - yMin));
    const toX = x => width / 2 + (x - (xMin + xMax) / 2) * scale;
    const toY = y => (height - 18) / 2 - (y - (yMin + yMax) / 2) * scale;
    const shortestReadableUnit = 70 / scale;
    const magnitude = 10 ** Math.floor(Math.log10(shortestReadableUnit));
    const metres = [1, 2, 5, 10].map(n => n * magnitude).find(n => n >= shortestReadableUnit);

    const fragment = document.createDocumentFragment();
    const grid = element("g", { stroke: "currentColor", "stroke-opacity": 0.10, "stroke-width": 1 });
    const step = scale * metres;
    for (let x = ((toX(0) % step) + step) % step; x <= width; x += step) {
      grid.append(element("line", { x1: x, x2: x, y1: 0, y2: height }));
    }
    for (let y = ((toY(0) % step) + step) % step; y <= height; y += step) {
      grid.append(element("line", { x1: 0, x2: width, y1: y, y2: y }));
    }
    fragment.append(grid);

    for (const method of methods.filter(method => visible.includes(method))) {
      const coords = data[method].slice(0, index + 1).map(([x, y]) => [toX(x), toY(y)]);
      const path = coords.map(([x, y], i) =>
        (i === 0 || breaks.has(i) ? "M" : "L") + x.toFixed(2) + " " + y.toFixed(2)
      ).join(" ");
      fragment.append(element("path", {
        d: path, fill: "none", stroke: colors[method], "stroke-width": method === "gt" ? 4.5 : 3,
        "stroke-linecap": "round", "stroke-linejoin": "round"
      }));
      const [x, y] = coords[index];
      fragment.append(element("circle", {
        cx: x, cy: y, r: 5.5, fill: colors[method], stroke: "var(--trajectory-marker-edge, #333b41)", "stroke-width": 1.5
      }));
    }

    const fontSize = width < 540 ? 18 : 16;
    const barX = 24;
    const barY = height - 19;
    fragment.append(element("path", {
      d: "M" + barX + " " + (barY - 6) + "v6h" + step + "v-6",
      stroke: "currentColor", "stroke-width": 2, fill: "none"
    }));
    fragment.append(element("text", { x: barX, y: barY - 12, fill: "currentColor", "font-size": fontSize }, metres + " m"));
    if (visible.length === 0) {
      fragment.append(element("text", {
        x: width / 2, y: height / 2, "text-anchor": "middle", fill: "currentColor", "font-size": fontSize + 3
      }, "Select a trajectory to display it."));
    }
    plot.replaceChildren(fragment);
    plot.setAttribute("aria-label", "Top-down human trajectories on " + sequence.selectedOptions[0].textContent + ". " + label + ".");
  }

  const sourceFps = 30;
  let timer = null;
  let startTime = 0;
  let startFrame = 0;
  let rate = 1;

  function pause(label = "Play path") {
    clearTimeout(timer);
    timer = null;
    playback.textContent = label;
  }

  function sourceFrameNow() {
    return startFrame + (performance.now() - startTime) * sourceFps * rate / 1000;
  }

  function advance() {
    const frames = window.footAnchorPaths[sequence.value].frames;
    const previous = Number(scrubber.value);
    let index = previous;
    const current = sourceFrameNow();
    while (index + 1 < frames.length && frames[index + 1] <= current) index++;
    if (index !== previous) {
      scrubber.value = index;
      draw();
    }
    if (index === frames.length - 1) {
      pause("Replay path");
      return;
    }
    // The next recorded source-frame ID also accounts for gaps in valid ground truth.
    const delay = (frames[index + 1] - current) * 1000 / (sourceFps * rate);
    timer = setTimeout(advance, Math.max(1, delay));
  }

  playback.addEventListener("click", () => {
    if (timer !== null) {
      pause("Resume path");
      return;
    }
    if (scrubber.value === scrubber.max) {
      scrubber.value = 0;
      draw();
    }
    startFrame = window.footAnchorPaths[sequence.value].frames[Number(scrubber.value)];
    startTime = performance.now();
    rate = Number(speed.value);
    playback.textContent = "Pause path";
    advance();
  });

  speed.addEventListener("change", () => {
    if (timer === null) return;
    clearTimeout(timer);
    startFrame = sourceFrameNow();
    startTime = performance.now();
    rate = Number(speed.value);
    advance();
  });

  function chooseSequence() {
    pause();
    const data = window.footAnchorPaths[sequence.value];
    scrubber.min = 0;
    scrubber.max = data.frames.length - 1;
    scrubber.step = 1;
    scrubber.value = scrubber.max;
    draw();
  }

  sequence.addEventListener("change", chooseSequence);
  scrubber.addEventListener("input", () => {
    pause();
    draw();
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && timer !== null) pause("Resume path");
  });
  checkboxes.forEach(box => box.addEventListener("change", draw));
  window.addEventListener("resize", draw);
  chooseSequence();
})();
