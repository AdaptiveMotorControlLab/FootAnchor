/* Local WebGL renderer for FootAnchor motion examples. */
(() => {
  const vertexShader = `
    attribute vec3 aPosition, aNormal, aColor;
    uniform vec3 uEye, uRight, uUp, uBack;
    uniform vec2 uProjection, uLineOffset;
    uniform float uStep, uPointSize;
    uniform mediump float uLayer;
    varying mediump vec3 vColor;
    void main() {
      vec3 relative = aPosition * uStep - uEye;
      float depth = -dot(relative, uBack);
      // Perspective depth with near = 0.025 m and far = 500 m.
      gl_Position = vec4(dot(relative, uRight) * uProjection.x,
                         dot(relative, uUp) * uProjection.y,
                         depth * 1.000100005 - 0.0500025, depth);
      gl_Position.xy += uLineOffset * gl_Position.w;
      gl_PointSize = clamp(uPointSize / max(depth, 0.15), 1.0, 16.0);
      if (uLayer < 0.5) {
        vec3 n = normalize(aNormal);
        float front = max(0.0, dot(n, normalize(uRight * -0.45 + uUp * 0.75 + uBack)));
        float sky = max(n.y, 0.0);
        float rim = pow(1.0 - abs(dot(n, uBack)), 2.0);
        vColor = vec3(1.0, 0.667, 0.20) * (0.60 + 0.38 * front + 0.11 * sky)
               + vec3(0.035, 0.031, 0.024) * rim;
      } else if (uLayer < 1.5) {
        vColor = mix(aColor, vec3(0.976, 0.970, 0.950), 0.24);
      } else if (uLayer < 2.5) {
        vColor = vec3(0.66, 0.30, 0.055);
      } else if (uLayer < 3.5) {
        vColor = vec3(0.04, 0.38, 0.42);
      } else {
        vColor = vec3(0.53, 0.72, 0.72);
      }
    }
  `;
  const fragmentShader = `
    precision mediump float;
    uniform mediump float uLayer;
    varying mediump vec3 vColor;
    void main() {
      if (uLayer > 0.5 && uLayer < 1.5 && distance(gl_PointCoord, vec2(0.5)) > 0.5) discard;
      gl_FragColor = vec4(vColor, 1.0);
    }
  `;

  function createProgram(gl) {
    const program = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, vertexShader], [gl.FRAGMENT_SHADER, fragmentShader]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program, shader);
      gl.deleteShader(shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
    return program;
  }

  const clamp = (n, low, high) => Math.max(low, Math.min(high, n));

  // Area-weighted vertex normals yield continuous shading across the original SMPL triangles.
  function normalsForPose(vertices, indices) {
    const normals = new Float32Array(vertices.length);
    for (let i = 0; i < indices.length; i += 3) {
      const a = indices[i] * 3, b = indices[i + 1] * 3, c = indices[i + 2] * 3;
      const ux = vertices[b] - vertices[a], uy = vertices[b + 1] - vertices[a + 1], uz = vertices[b + 2] - vertices[a + 2];
      const vx = vertices[c] - vertices[a], vy = vertices[c + 1] - vertices[a + 1], vz = vertices[c + 2] - vertices[a + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      for (let j = i; j < i + 3; j++) {
        const off = indices[j] * 3;
        normals[off] += nx; normals[off + 1] += ny; normals[off + 2] += nz;
      }
    }
    const packed = new Int8Array(normals.length);
    for (let i = 0; i < normals.length; i += 3) {
      const factor = 127 / (Math.hypot(normals[i], normals[i + 1], normals[i + 2]) || 1);
      packed[i] = Math.round(normals[i] * factor);
      packed[i + 1] = Math.round(normals[i + 1] * factor);
      packed[i + 2] = Math.round(normals[i + 2] * factor);
    }
    return packed;
  }

  // Five world-space vertices per frame: optical center, then image corners clockwise from top left.
  function cameraFrustums(meta, centers, rotations, perFrameIntrinsics) {
    const { width, height, fx, fy, cx, cy } = meta.intrinsics;
    const fixed = [fx, fy, cx, cy];
    const pixels = [[0, 0], [width, 0], [width, height], [0, height]];
    const depth = 0.35; // drawing distance in metres along the source camera's optical axis
    const points = new Float32Array(meta.frameCount * 15);
    for (let frame = 0; frame < meta.frameCount; frame++) {
      const [focalX, focalY, centerX, centerY] = perFrameIntrinsics
        ? perFrameIntrinsics.subarray(frame * 4, frame * 4 + 4) : fixed;
      const corners = pixels.map(([u, v]) => [
        depth * (u - centerX) / focalX, depth * (v - centerY) / focalY, depth
      ]);
      const base = frame * 15;
      for (let axis = 0; axis < 3; axis++) {
        const center = centers[frame * 3 + axis] * meta.positionStep;
        points[base + axis] = center;
        // OpenCV camera-to-world is row-major. Camera X points right, Y down, and Z forward.
        const row = frame * 9 + axis * 3;
        for (let corner = 0; corner < 4; corner++) {
          const [x, y, z] = corners[corner];
          points[base + (corner + 1) * 3 + axis] = center
            + rotations[row] * x + rotations[row + 1] * y + rotations[row + 2] * z;
        }
      }
    }
    return points;
  }

  async function create(container, options = {}) {
    const manifest = new URL(options.manifestUrl, document.baseURI);
    const canvas = document.createElement("canvas");
    canvas.tabIndex = 0;
    canvas.setAttribute("aria-label", "Interactive 3D scene. Arrow keys rotate, Shift and arrows pan, plus and minus zoom, Home resets the view.");
    Object.assign(canvas.style, { display: "block", width: "100%", height: "100%", touchAction: "none", cursor: "grab" });
    const notice = document.createElement("p");
    notice.setAttribute("role", "status");
    notice.className = "viewer-status-message";
    notice.textContent = "Loading 3D reconstruction…";
    container.replaceChildren(notice);
    try {
      const gl = canvas.getContext("webgl", { antialias: true, alpha: false, depth: true, powerPreference: "low-power" });
      if (!gl) throw Error("WebGL is unavailable. Enable hardware acceleration or open this page in a WebGL-capable browser.");
      async function load(url, format) {
        const response = await fetch(url);
        if (!response.ok) throw Error("The 3D reconstruction could not be loaded.");
        return response[format]();
      }
      const meta = await load(manifest, "json");
      const binary = await load(new URL(meta.binary, manifest), "arrayBuffer");
      const times = meta.times || meta.frameIds.map(id => (id - meta.frameIds[0]) / meta.sourceFps);
      const program = createProgram(gl);
      const buffers = [];
      const makeBuffer = (target, array) => {
        const buffer = gl.createBuffer();
        gl.bindBuffer(target, buffer);
        gl.bufferData(target, array, gl.STATIC_DRAW);
        buffers.push(buffer);
        return buffer;
      };
      const array = (name, Type) => new Type(binary, meta.buffers[name].byteOffset, meta.buffers[name].count);
      const vertices = array("vertices", Int16Array);
      const indices = array("faces", Uint16Array);
      const mesh = makeBuffer(gl.ARRAY_BUFFER, vertices);
      const faces = makeBuffer(gl.ELEMENT_ARRAY_BUFFER, indices);
      const points = makeBuffer(gl.ARRAY_BUFFER, array("points", Int16Array));
      const colors = makeBuffer(gl.ARRAY_BUFFER, array("colors", Uint8Array));
      const path = makeBuffer(gl.ARRAY_BUFFER, array("pelvis", Int16Array));
      const cameraKs = meta.buffers.intrinsics ? array("intrinsics", Float32Array) : null;
      const frustums = cameraFrustums(meta, array("cameraCenters", Int16Array), array("cameraRotations", Float32Array), cameraKs);
      const frustumVertices = makeBuffer(gl.ARRAY_BUFFER, frustums);
      // Each group connects the corners of a single camera in its recorded world pose.
      const edges = [0, 1, 0, 2, 0, 3, 0, 4, 1, 2, 2, 3, 3, 4, 4, 1];
      const indicesByFrame = new Uint16Array(meta.frameCount * edges.length);
      for (let row = 0; row < meta.frameCount; row++) {
        indicesByFrame.set(edges.map(vertex => row * 5 + vertex), row * edges.length);
      }
      const frustumEdges = makeBuffer(gl.ELEMENT_ARRAY_BUFFER, indicesByFrame);
      const normals = new Map();
      const position = gl.getAttribLocation(program, "aPosition");
      const color = gl.getAttribLocation(program, "aColor");
      const normal = gl.getAttribLocation(program, "aNormal");
      const uniforms = {};
      for (const name of ["Eye", "Right", "Up", "Back", "Projection", "Layer", "Step", "PointSize", "LineOffset"]) {
        uniforms[name] = gl.getUniformLocation(program, "u" + name);
      }
      const stride = 3 * meta.vertexCount;
      const initialTarget = meta.camera.target.slice();
      const offset = meta.camera.position.map((v, i) => v - initialTarget[i]);
      const initialDistance = Math.hypot(...offset);
      const tanFov = Math.tan((meta.camera.verticalFovDegrees || 42) * Math.PI / 360);
      const initialYaw = Math.atan2(offset[0], offset[2]);
      const initialPitch = Math.asin(offset[1] / initialDistance);
      let target, yaw, pitch, radius, viewportFit;
      let frame = meta.frameCount - 1, mode = "trail", request = 0, disposed = false;
      const visible = { mesh: true, scene: true, trail: true, camera: false };
      const poseSamples = [];
      // Use the same source times for the body and its camera frustum.
      const trailIntervalSeconds = Number(options.trailIntervalSeconds ?? 1);
      let nextTime = 0;
      for (let i = 0; i < meta.frameCount; i++) {
        if (times[i] + 1e-7 >= nextTime) {
          poseSamples.push(i);
          nextTime += trailIntervalSeconds;
        }
      }

      function fitFactor() {
        const aspect = Math.max(0.3, canvas.clientWidth / Math.max(canvas.clientHeight, 1));
        return Math.max(1, (meta.camera.fitAspect || 1.45) / aspect);
      }
      function resetView() {
        target = [...initialTarget];
        yaw = initialYaw;
        pitch = initialPitch;
        // The saved camera fits a landscape viewport. Use the same horizontal field on narrow screens.
        viewportFit = fitFactor();
        radius = initialDistance * viewportFit;
        if (visible.camera) fitFrustums();
        invalidate();
      }
      function fitFrustums() {
        // Keep the orbit target and angle. Widen the view only if a frustum corner would fall outside it during playback.
        const axes = basis();
        const aspect = Math.max(0.3, canvas.clientWidth / Math.max(canvas.clientHeight, 1));
        for (let i = 0; i < frustums.length; i += 3) {
          const local = target.map((v, axis) => frustums[i + axis] - v);
          const dot = v => v[0] * local[0] + v[1] * local[1] + v[2] * local[2];
          const extent = Math.max(Math.abs(dot(axes.right)) / aspect, Math.abs(dot(axes.up)));
          radius = Math.max(radius, dot(axes.back) + extent / (tanFov * 0.89) + 0.08);
        }
      }
      function basis() {
        const sy = Math.sin(yaw), cy = Math.cos(yaw), sp = Math.sin(pitch), cp = Math.cos(pitch);
        return { right: [cy, 0, -sy], up: [-sy * sp, cp, -cy * sp], back: [sy * cp, sp, cy * cp] };
      }
      function bindAttribute(location, buffer, type, normalized = false, offsetBytes = 0) {
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        gl.enableVertexAttribArray(location);
        gl.vertexAttribPointer(location, 3, type, normalized, 0, offsetBytes);
      }
      function body(index) {
        if (!normals.has(index)) {
          const coords = vertices.subarray(index * stride, (index + 1) * stride);
          normals.set(index, makeBuffer(gl.ARRAY_BUFFER, normalsForPose(coords, indices)));
        }
        bindAttribute(position, mesh, gl.SHORT, false, index * stride * 2);
        bindAttribute(normal, normals.get(index), gl.BYTE, true);
        gl.drawElements(gl.TRIANGLES, indices.length, gl.UNSIGNED_SHORT, 0);
      }
      function draw() {
        request = 0;
        if (disposed || !canvas.clientWidth || !canvas.clientHeight) return;
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const width = Math.round(canvas.clientWidth * dpr), height = Math.round(canvas.clientHeight * dpr);
        if (canvas.width !== width || canvas.height !== height) {
          canvas.width = width;
          canvas.height = height;
        }
        const axes = basis();
        const eye = target.map((v, i) => v + radius * axes.back[i]);
        gl.viewport(0, 0, width, height);
        gl.clearColor(0.976, 0.970, 0.950, 1);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.enable(gl.DEPTH_TEST);
        gl.useProgram(program);
        for (const [name, vector] of [["Eye", eye], ["Right", axes.right], ["Up", axes.up], ["Back", axes.back]]) {
          gl.uniform3fv(uniforms[name], vector);
        }
        gl.uniform2f(uniforms.Projection, height / (width * tanFov), 1 / tanFov);
        gl.uniform2f(uniforms.LineOffset, 0, 0);
        gl.uniform1f(uniforms.Step, meta.positionStep);
        gl.uniform1f(uniforms.PointSize, height * 0.027 / tanFov);
        gl.disableVertexAttribArray(normal);
        gl.vertexAttrib3f(normal, 0, 1, 0);
        gl.disableVertexAttribArray(color);
        if (visible.scene) {
          gl.uniform1f(uniforms.Layer, 1);
          bindAttribute(position, points, gl.SHORT);
          bindAttribute(color, colors, gl.UNSIGNED_BYTE, true);
          gl.drawArrays(gl.POINTS, 0, meta.pointCount);
          // Treat the sparse reconstruction as a backdrop so outlier points cannot hide a foot.
          gl.clear(gl.DEPTH_BUFFER_BIT);
          gl.disableVertexAttribArray(color);
        }
        if (visible.trail && frame > 0) {
          gl.uniform1f(uniforms.Layer, 2);
          bindAttribute(position, path, gl.SHORT);
          gl.drawArrays(gl.LINE_STRIP, 0, frame + 1);
        }
        const history = mode === "trail" ? poseSamples.filter(row => row < frame) : [];
        if (visible.mesh) {
          gl.uniform1f(uniforms.Layer, 0);
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, faces);
          for (const row of history) body(row);
          body(frame);
        }
        if (visible.camera) {
          gl.disableVertexAttribArray(normal);
          bindAttribute(position, frustumVertices, gl.FLOAT);
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, frustumEdges);
          gl.uniform1f(uniforms.Step, 1);
          const bytesPerFrustum = edges.length * Uint16Array.BYTES_PER_ELEMENT;
          gl.uniform1f(uniforms.Layer, 3);
          // Emphasize the current camera even when native lines are limited to one pixel.
          for (const [dx, dy] of [[-1,0],[1,0],[0,-1],[0,1],[0,0]]) {
            gl.uniform2f(uniforms.LineOffset, dx * dpr / width, dy * dpr / height);
            gl.drawElements(gl.LINES, edges.length, gl.UNSIGNED_SHORT, frame * bytesPerFrustum);
          }
          gl.uniform2f(uniforms.LineOffset, 0, 0);
          gl.uniform1f(uniforms.Layer, 4);
          for (const row of history) {
            gl.drawElements(gl.LINES, edges.length, gl.UNSIGNED_SHORT, row * bytesPerFrustum);
          }
        }
      }
      function invalidate() {
        if (!disposed && !request) request = requestAnimationFrame(draw);
      }
      function orbit(dx, dy) {
        yaw -= dx * 0.008;
        pitch = clamp(pitch + dy * 0.008, -1.49, 1.49);
        invalidate();
      }
      function pan(dx, dy) {
        const axes = basis();
        const metresPerPixel = 2 * radius * tanFov / Math.max(canvas.clientHeight, 1);
        target = target.map((v, i) => v + (dy * axes.up[i] - dx * axes.right[i]) * metresPerPixel);
        invalidate();
      }
      function zoom(factor) {
        radius = clamp(radius * factor, 0.25, Math.max(initialDistance * 18, 50));
        invalidate();
      }

      const pointers = new Map();
      const events = new AbortController();
      const listen = (type, callback, extra = {}) => canvas.addEventListener(type, callback, { ...extra, signal: events.signal });
      listen("contextmenu", event => event.preventDefault());
      listen("pointerdown", event => {
        canvas.focus({ preventScroll: true });
        canvas.setPointerCapture(event.pointerId);
        pointers.set(event.pointerId, { x: event.clientX, y: event.clientY, pan: event.button !== 0 || event.shiftKey });
        canvas.style.cursor = "grabbing";
      });
      listen("pointermove", event => {
        const old = pointers.get(event.pointerId);
        if (!old) return;
        const dx = event.clientX - old.x, dy = event.clientY - old.y;
        if (pointers.size === 1) {
          if (old.pan || event.shiftKey) pan(dx, dy);
          else orbit(dx, dy);
        } else if (pointers.size === 2) {
          const other = [...pointers.entries()].find(([id]) => id !== event.pointerId)[1];
          const previous = Math.hypot(old.x - other.x, old.y - other.y);
          const current = Math.hypot(event.clientX - other.x, event.clientY - other.y);
          if (previous > 1 && current > 1) zoom(previous / current);
          pan(dx / 2, dy / 2);
        }
        old.x = event.clientX;
        old.y = event.clientY;
      });
      listen("lostpointercapture", event => {
        pointers.delete(event.pointerId);
        if (!pointers.size) canvas.style.cursor = "grab";
      });
      listen("wheel", event => {
        event.preventDefault();
        const units = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? canvas.clientHeight : 1;
        zoom(Math.exp(clamp(event.deltaY * units * 0.0013, -1.5, 1.5)));
      }, { passive: false });
      listen("keydown", event => {
        const direction = { ArrowLeft: [-14, 0], ArrowRight: [14, 0], ArrowUp: [0, -14], ArrowDown: [0, 14] }[event.key];
        if (direction) (event.shiftKey ? pan : orbit)(...direction);
        else if (event.key === "+" || event.key === "=") zoom(0.85);
        else if (event.key === "-" || event.key === "_") zoom(1.18);
        else if (event.key === "Home") resetView();
        else return;
        event.preventDefault();
      });

      const observer = new ResizeObserver(() => {
        if (!canvas.clientWidth || !canvas.clientHeight) return;
        const next = fitFactor();
        radius *= next / viewportFit;
        viewportFit = next;
        if (visible.camera) fitFrustums();
        invalidate();
      });
      container.replaceChildren(canvas);
      observer.observe(container);
      resetView();
      return {
        frameCount: meta.frameCount, fps: meta.fps, sourceFrames: meta.frameIds, times,
        setFrame(index) {
          const next = clamp(Math.round(index), 0, meta.frameCount - 1);
          if (next === frame) return;
          frame = next;
          invalidate();
          options.onFrame?.(frame);
        },
        setMode(next) {
          mode = next === "frame" ? "frame" : "trail";
          invalidate();
        },
        setVisible(layer, enabled) {
          if (layer === "camera" && enabled && !visible.camera) fitFrustums();
          visible[layer] = Boolean(enabled);
          invalidate();
        },
        resetView,
        dispose() {
          disposed = true;
          cancelAnimationFrame(request);
          observer.disconnect();
          events.abort();
          buffers.forEach(buffer => gl.deleteBuffer(buffer));
          gl.deleteProgram(program);
          canvas.remove();
        }
      };
    } catch (error) {
      notice.textContent = error.message.startsWith("WebGL") ? error.message : "The 3D reconstruction could not be loaded. Refresh this page to try again.";
      container.replaceChildren(notice);
      throw error;
    }
  }
  window.MotionViewer = { create };
})();
