// Minimal offline 360° viewer: WebGL full-screen quad, per-pixel ray -> equirectangular lookup.
(function () {
  const VS = `attribute vec2 p; varying vec2 v; void main(){ v=p; gl_Position=vec4(p,0.,1.); }`;
  const FS = `precision highp float; varying vec2 v; uniform sampler2D tex;
    uniform float yaw, pitch, tanHalf, aspect;
    void main(){
      vec3 d = normalize(vec3(v.x*tanHalf*aspect, v.y*tanHalf, 1.0));
      float cp=cos(pitch), sp=sin(pitch);
      d = vec3(d.x, d.y*cp + d.z*sp, -d.y*sp + d.z*cp);       // pitch (look up = positive)
      float cy=cos(yaw), sy=sin(yaw);
      d = vec3(d.x*cy + d.z*sy, d.y, -d.x*sy + d.z*cy);       // yaw (turn right = positive)
      float lon = atan(d.x, d.z);                             // 0 = image centre
      float lat = asin(clamp(d.y, -1.0, 1.0));
      vec2 uv = vec2(lon/6.28318530718 + 0.5, 0.5 - lat/3.14159265359);
      gl_FragColor = texture2D(tex, uv);
    }`;

  class PanoViewer {
    constructor(canvas) {
      this.c = canvas;
      const gl = canvas.getContext("webgl", { antialias: false, preserveDrawingBuffer: false });
      this.gl = gl;
      this.yaw = 0; this.pitch = 0; this.fov = 90;
      if (!gl) return;
      const sh = (t, s) => { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); return o; };
      const pr = gl.createProgram();
      gl.attachShader(pr, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, FS));
      gl.linkProgram(pr); gl.useProgram(pr);
      this.u = {}; for (const n of ["yaw", "pitch", "tanHalf", "aspect"]) this.u[n] = gl.getUniformLocation(pr, n);
      const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
      const loc = gl.getAttribLocation(pr, "p"); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
      this.tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, this.tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      this._bind();
      new ResizeObserver(() => this.draw()).observe(canvas);
    }
    get ok() { return !!this.gl; }
    load(url) {
      return new Promise((res, rej) => {
        const img = new Image();
        img.onload = () => {
          const gl = this.gl; if (!gl) return rej(new Error("WebGL unavailable"));
          let src = img;
          const max = gl.getParameter(gl.MAX_TEXTURE_SIZE);
          const pot = (n) => (n & (n - 1)) === 0;
          if (img.width > max || !pot(img.width) || !pot(img.height)) {  // REPEAT needs power-of-two in WebGL1
            let w = 1; while (w * 2 <= Math.min(img.width, max)) w *= 2;
            const cv = document.createElement("canvas"); cv.width = w; cv.height = w / 2;
            cv.getContext("2d").drawImage(img, 0, 0, w, w / 2); src = cv;
          }
          gl.bindTexture(gl.TEXTURE_2D, this.tex);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, src);
          this.reset(); res();
        };
        img.onerror = () => rej(new Error("could not load preview"));
        img.src = url;
      });
    }
    reset() { this.yaw = 0; this.pitch = 0; this.fov = 90; this.draw(); }
    draw() {
      const gl = this.gl; if (!gl) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.round(this.c.clientWidth * dpr)), h = Math.max(1, Math.round(this.c.clientHeight * dpr));
      if (this.c.width !== w || this.c.height !== h) { this.c.width = w; this.c.height = h; }
      gl.viewport(0, 0, w, h);
      gl.uniform1f(this.u.yaw, this.yaw * Math.PI / 180);
      gl.uniform1f(this.u.pitch, this.pitch * Math.PI / 180);
      gl.uniform1f(this.u.tanHalf, Math.tan(this.fov * Math.PI / 360));
      gl.uniform1f(this.u.aspect, w / h);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }
    _bind() {
      const c = this.c; let drag = null;
      c.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, yaw: this.yaw, pitch: this.pitch }; c.setPointerCapture(e.pointerId); c.classList.add("dragging"); this.onInteract && this.onInteract(); });
      c.addEventListener("pointermove", (e) => {
        if (!drag) return;
        const k = this.fov / c.clientHeight;
        this.yaw = drag.yaw - (e.clientX - drag.x) * k;
        this.pitch = Math.max(-89, Math.min(89, drag.pitch + (e.clientY - drag.y) * k));
        this.draw();
      });
      const end = () => { drag = null; c.classList.remove("dragging"); };
      c.addEventListener("pointerup", end); c.addEventListener("pointercancel", end);
      c.addEventListener("wheel", (e) => { e.preventDefault(); this.fov = Math.max(30, Math.min(120, this.fov * Math.exp(e.deltaY * 0.001))); this.draw(); }, { passive: false });
      c.addEventListener("dblclick", () => this.reset());
    }
  }
  window.PanoViewer = PanoViewer;
})();
