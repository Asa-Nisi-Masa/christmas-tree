window.createTreeDrawer = function createTreeDrawer({ showToast, onDrawStateChange }) {
    const FLUSH_INTERVAL_MS = 50;
    const FADE_INTERVAL_MS = 100;
    const FADE_FACTOR = 0.86;

    const canvas = document.getElementById("tree-canvas");
    const ctx = canvas.getContext("2d");
    const overlay = document.getElementById("draw-empty-state");
    const rotateSlider = document.getElementById("rotate-slider");
    const rotateValue = document.getElementById("rotate-value");
    const brushSlider = document.getElementById("brush-slider");
    const brushValue = document.getElementById("brush-value");
    const frontOnlyToggle = document.getElementById("front-only-toggle");
    const fadeToggle = document.getElementById("fade-toggle");
    const eraserBtn = document.getElementById("eraser-btn");
    const clearBtn = document.getElementById("draw-clear-btn");
    const swatches = Array.from(document.querySelectorAll(".swatch[data-color]"));
    const customColorInput = document.getElementById("custom-color");
    const customColorSwatch = customColorInput.closest(".swatch-custom");

    let leds = []; // { id, x, y, z, sx, sy, rz }
    let pixelColors = new Map(); // id -> [r, g, b]
    let pendingUpdates = new Map(); // id -> [r, g, b]
    let bounds = { yMin: -1, yMax: 1, r95: 1 };

    let loaded = false;
    let loading = false;
    let angleDeg = 0;
    let brushRadius = Number(brushSlider.value) || 28;
    let currentColor = hexToRgb("#ff2a2a");
    let eraserMode = false;

    let isPointerDown = false;
    let lastPoint = null;
    let hoverPoint = null;

    let inFlight = false;
    let flushTimer = null;
    let fadeTimer = null;
    let lastFlushTime = 0;
    let cssWidth = 0;
    let cssHeight = 0;

    function hexToRgb(hex) {
        const clean = hex.replace("#", "");
        return [
            parseInt(clean.slice(0, 2), 16),
            parseInt(clean.slice(2, 4), 16),
            parseInt(clean.slice(4, 6), 16),
        ];
    }

    function colorsEqual(a, b) {
        return a[0] === b[0] && a[1] === b[1] && a[2] === b[2];
    }

    function computeBounds(rawCoords) {
        const ys = rawCoords.map((c) => c[2]);
        const rs = rawCoords.map((c) => Math.hypot(c[1], c[3])).sort((a, b) => a - b);
        const yMin = Math.min(...ys);
        const yMax = Math.max(...ys);
        const p95Idx = Math.min(rs.length - 1, Math.floor(rs.length * 0.95));
        const r95 = rs[p95Idx] || 1;
        return { yMin, yMax, r95 };
    }

    function resizeCanvas() {
        const rect = canvas.getBoundingClientRect();
        if (rect.width === 0 || rect.height === 0) return;

        const dpr = window.devicePixelRatio || 1;
        cssWidth = rect.width;
        cssHeight = rect.height;
        canvas.width = Math.round(cssWidth * dpr);
        canvas.height = Math.round(cssHeight * dpr);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

        projectAll();
        render();
    }

    function projectAll() {
        if (!leds.length || !cssWidth || !cssHeight) return;

        const rad = (angleDeg * Math.PI) / 180;
        const cos = Math.cos(rad);
        const sin = Math.sin(rad);

        const padY = cssHeight * 0.08;
        const usableH = cssHeight - 2 * padY;
        const ySpan = bounds.yMax - bounds.yMin || 1;
        const maxHalfW = Math.min(cssWidth * 0.42, usableH * 0.44);

        for (const led of leds) {
            const rx = led.x * cos - led.z * sin;
            const rz = led.x * sin + led.z * cos;
            led.rx = rx;
            led.rz = rz;
            led.sx = cssWidth / 2 + (rx / bounds.r95) * maxHalfW;
            led.sy = cssHeight - padY - ((led.y - bounds.yMin) / ySpan) * usableH;
        }

        // Painter's algorithm: draw back LEDs first, front LEDs on top
        leds.sort((a, b) => a.rz - b.rz);
    }

    function render() {
        if (!cssWidth || !cssHeight) return;
        ctx.clearRect(0, 0, cssWidth, cssHeight);

        const depthThreshold = -0.08 * bounds.r95;

        for (const led of leds) {
            const color = pixelColors.get(led.id);
            const isFront = led.rz >= depthThreshold;

            if (color && (color[0] > 0 || color[1] > 0 || color[2] > 0)) {
                const [r, g, b] = color;
                const glowR = isFront ? 9.5 : 6.5;
                const coreR = isFront ? 4.4 : 3.0;

                ctx.beginPath();
                ctx.arc(led.sx, led.sy, glowR, 0, Math.PI * 2);
                ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${isFront ? 0.3 : 0.16})`;
                ctx.fill();

                ctx.beginPath();
                ctx.arc(led.sx, led.sy, coreR, 0, Math.PI * 2);
                ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
                ctx.fill();
            } else {
                ctx.beginPath();
                ctx.arc(led.sx, led.sy, isFront ? 2.8 : 2.0, 0, Math.PI * 2);
                ctx.fillStyle = isFront ? "rgba(180, 200, 225, 0.32)" : "rgba(130, 150, 180, 0.12)";
                ctx.fill();
            }
        }

        if (hoverPoint) {
            ctx.beginPath();
            ctx.arc(hoverPoint.x, hoverPoint.y, brushRadius, 0, Math.PI * 2);
            ctx.strokeStyle = eraserMode
                ? "rgba(248, 81, 73, 0.7)"
                : `rgba(${currentColor[0]}, ${currentColor[1]}, ${currentColor[2]}, 0.75)`;
            ctx.lineWidth = 1.5;
            ctx.stroke();
        }
    }

    function distToSegmentSq(px, py, ax, ay, bx, by) {
        const abx = bx - ax;
        const aby = by - ay;
        const lenSq = abx * abx + aby * aby;
        if (lenSq === 0) {
            const dx = px - ax;
            const dy = py - ay;
            return dx * dx + dy * dy;
        }
        const t = Math.max(0, Math.min(1, ((px - ax) * abx + (py - ay) * aby) / lenSq));
        const cx = ax + t * abx;
        const cy = ay + t * aby;
        const dx = px - cx;
        const dy = py - cy;
        return dx * dx + dy * dy;
    }

    function paintSegment(a, b) {
        if (!leds.length) return;

        const rSq = brushRadius * brushRadius;
        const frontOnly = frontOnlyToggle.checked;
        const depthThreshold = -0.08 * bounds.r95;
        const targetColor = eraserMode ? [0, 0, 0] : currentColor;

        let changed = false;
        for (const led of leds) {
            if (frontOnly && led.rz < depthThreshold) continue;
            if (distToSegmentSq(led.sx, led.sy, a.x, a.y, b.x, b.y) <= rSq) {
                const prev = pixelColors.get(led.id) || [0, 0, 0];
                if (!colorsEqual(prev, targetColor)) {
                    const copy = [targetColor[0], targetColor[1], targetColor[2]];
                    pixelColors.set(led.id, copy);
                    pendingUpdates.set(led.id, copy);
                    changed = true;
                }
            }
        }

        if (changed) {
            render();
            scheduleFlush();
            ensureFadeLoop();
        }
    }

    function stopFadeLoop() {
        if (fadeTimer !== null) {
            clearInterval(fadeTimer);
            fadeTimer = null;
        }
    }

    function ensureFadeLoop() {
        if (!fadeToggle.checked || fadeTimer !== null || pixelColors.size === 0) return;
        fadeTimer = setInterval(stepFade, FADE_INTERVAL_MS);
    }

    function stepFade() {
        if (!fadeToggle.checked || pixelColors.size === 0) {
            stopFadeLoop();
            return;
        }

        let changed = false;
        for (const [id, rgb] of Array.from(pixelColors.entries())) {
            const nr = Math.floor(rgb[0] * FADE_FACTOR);
            const ng = Math.floor(rgb[1] * FADE_FACTOR);
            const nb = Math.floor(rgb[2] * FADE_FACTOR);

            if (nr !== rgb[0] || ng !== rgb[1] || nb !== rgb[2]) {
                const next = [nr, ng, nb];
                if (nr === 0 && ng === 0 && nb === 0) {
                    pixelColors.delete(id);
                } else {
                    pixelColors.set(id, next);
                }
                pendingUpdates.set(id, next);
                changed = true;
            }
        }

        if (changed) {
            render();
            scheduleFlush();
        }

        if (pixelColors.size === 0) {
            stopFadeLoop();
        }
    }

    function scheduleFlush() {
        if (inFlight || flushTimer !== null) return;
        const elapsed = performance.now() - lastFlushTime;
        const delay = Math.max(0, FLUSH_INTERVAL_MS - elapsed);
        flushTimer = setTimeout(flushUpdates, delay);
    }

    async function flushUpdates() {
        flushTimer = null;
        if (inFlight || pendingUpdates.size === 0) return;

        const batch = [];
        for (const [id, rgb] of pendingUpdates.entries()) {
            batch.push([id, rgb[0], rgb[1], rgb[2]]);
        }
        pendingUpdates.clear();

        inFlight = true;
        lastFlushTime = performance.now();

        try {
            const res = await fetch("/draw", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ pixels: batch }),
            });
            if (!res.ok) {
                const data = await res.json().catch(() => ({}));
                throw new Error(data.error || `HTTP ${res.status}`);
            }
            onDrawStateChange(true);
        } catch (err) {
            showToast(`Draw failed: ${err.message}`, true);
        } finally {
            inFlight = false;
            if (pendingUpdates.size > 0) {
                scheduleFlush();
            }
        }
    }

    async function clearTree() {
        stopFadeLoop();
        if (flushTimer !== null) {
            clearTimeout(flushTimer);
            flushTimer = null;
        }
        pixelColors.clear();
        pendingUpdates.clear();
        render();

        try {
            const res = await fetch("/draw", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ clear: true }),
            });
            if (!res.ok) {
                const data = await res.json().catch(() => ({}));
                throw new Error(data.error || `HTTP ${res.status}`);
            }
            onDrawStateChange(false);
        } catch (err) {
            showToast(`Failed to clear tree: ${err.message}`, true);
        }
    }

    async function loadCoords() {
        if (loaded || loading) return;
        loading = true;
        overlay.textContent = "Loading tree...";
        overlay.hidden = false;

        try {
            const res = await fetch("/coords", { cache: "no-store" });
            const data = await res.json().catch(() => ({}));
            if (!res.ok) {
                throw new Error(data.error || `HTTP ${res.status}`);
            }

            const raw = data.coords || [];
            if (!raw.length) {
                throw new Error("No LED coordinates available");
            }

            bounds = computeBounds(raw);
            leds = raw.map(([id, x, y, z]) => ({ id, x, y, z, rx: 0, rz: 0, sx: 0, sy: 0 }));
            loaded = true;
            overlay.hidden = true;
            resizeCanvas();
        } catch (err) {
            overlay.textContent = err.message;
            overlay.hidden = false;
        } finally {
            loading = false;
        }
    }

    function getCanvasPoint(e) {
        const rect = canvas.getBoundingClientRect();
        return { x: e.clientX - rect.left, y: e.clientY - rect.top };
    }

    function setActiveColor(hex, activeSwatchEl) {
        currentColor = hexToRgb(hex);
        eraserMode = false;
        eraserBtn.classList.remove("is-active");
        eraserBtn.setAttribute("aria-pressed", "false");

        for (const s of swatches) {
            s.classList.toggle("is-active", s === activeSwatchEl);
        }
        customColorSwatch.classList.toggle("is-active", activeSwatchEl === customColorSwatch);
    }

    canvas.addEventListener("pointerdown", (e) => {
        if (!loaded) return;
        e.preventDefault();
        canvas.setPointerCapture(e.pointerId);
        isPointerDown = true;
        const pt = getCanvasPoint(e);
        lastPoint = pt;
        hoverPoint = e.pointerType === "mouse" ? pt : null;
        paintSegment(pt, pt);
    });

    canvas.addEventListener("pointermove", (e) => {
        if (!loaded) return;
        const pt = getCanvasPoint(e);
        if (e.pointerType === "mouse") {
            hoverPoint = pt;
        }
        if (isPointerDown) {
            e.preventDefault();
            paintSegment(lastPoint || pt, pt);
            lastPoint = pt;
        } else if (e.pointerType === "mouse") {
            render();
        }
    });

    function endStroke() {
        isPointerDown = false;
        lastPoint = null;
    }

    canvas.addEventListener("pointerup", endStroke);
    canvas.addEventListener("pointercancel", endStroke);
    canvas.addEventListener("pointerleave", () => {
        hoverPoint = null;
        render();
    });

    rotateSlider.addEventListener("input", () => {
        angleDeg = Number(rotateSlider.value);
        rotateValue.textContent = `${angleDeg}\u00B0`;
        projectAll();
        render();
    });

    brushSlider.addEventListener("input", () => {
        brushRadius = Number(brushSlider.value);
        brushValue.textContent = `${brushRadius}px`;
        if (hoverPoint) render();
    });

    for (const swatch of swatches) {
        swatch.addEventListener("click", () => {
            setActiveColor(swatch.dataset.color, swatch);
        });
    }

    customColorInput.addEventListener("input", () => {
        customColorSwatch.style.setProperty("--swatch", customColorInput.value);
        customColorSwatch.style.background = customColorInput.value;
        setActiveColor(customColorInput.value, customColorSwatch);
    });

    eraserBtn.addEventListener("click", () => {
        eraserMode = !eraserMode;
        eraserBtn.classList.toggle("is-active", eraserMode);
        eraserBtn.setAttribute("aria-pressed", String(eraserMode));
    });

    clearBtn.addEventListener("click", clearTree);

    fadeToggle.addEventListener("change", () => {
        if (fadeToggle.checked) {
            ensureFadeLoop();
        } else {
            stopFadeLoop();
        }
    });

    window.addEventListener("resize", () => {
        if (loaded) resizeCanvas();
    });

    return {
        activate() {
            loadCoords();
            requestAnimationFrame(resizeCanvas);
        },
        reloadCoords() {
            loaded = false;
            leds = [];
            pixelColors.clear();
            pendingUpdates.clear();
        },
        clearLocal() {
            stopFadeLoop();
            pixelColors.clear();
            pendingUpdates.clear();
            render();
        },
    };
};
