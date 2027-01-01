window.createTreeScanner = function createTreeScanner({ showToast, onCoordsSaved }) {
    const MAX_CAPTURE_DIM = 960;
    const MIN_ON_DIFF = 18;
    const MIN_BIT_DIFF = 6;
    const MAX_CLUSTER_STD = 28;
    const MAX_SHAKE_SHIFT = 14;

    const video = document.getElementById("scan-video");
    const overlayCanvas = document.getElementById("scan-overlay");
    const overlayCtx = overlayCanvas.getContext("2d");
    const statusBanner = document.getElementById("scan-status-banner");
    const cameraMessage = document.getElementById("scan-camera-message");

    const captureBtn = document.getElementById("scan-capture-btn");
    const keepBtn = document.getElementById("scan-keep-btn");
    const retakeBtn = document.getElementById("scan-retake-btn");
    const resetBtn = document.getElementById("scan-reset-btn");
    const coverageText = document.getElementById("scan-coverage-text");
    const viewsListEl = document.getElementById("scan-views-list");

    const previewBtn = document.getElementById("scan-preview-btn");
    const saveBtn = document.getElementById("scan-save-btn");
    const previewCard = document.getElementById("scan-preview-card");
    const previewStats = document.getElementById("scan-preview-stats");
    const previewCanvas = document.getElementById("scan-preview-canvas");
    const previewCtx = previewCanvas.getContext("2d");
    const rotateSlider = document.getElementById("scan-rotate-slider");
    const rotateValue = document.getElementById("scan-rotate-value");

    const brightnessSlider = document.getElementById("scan-brightness-slider");
    const brightnessValue = document.getElementById("scan-brightness-value");
    const settleSlider = document.getElementById("scan-settle-slider");
    const settleValue = document.getElementById("scan-settle-value");

    const offscreen = document.createElement("canvas");
    const offCtx = offscreen.getContext("2d", { willReadFrequently: true });

    let stream = null;
    let config = null;
    let isScanning = false;
    let isReconstructing = false;
    let pendingView = null; // { width, height, points: [[id, x, y], ...] }
    let savedViews = []; // array of kept views
    let nextViewNum = 1;
    let previewCoords = null; // [[id, x, y, z], ...]
    let previewBounds = { yMin: -1, yMax: 1, r95: 1 };
    let previewAngleDeg = 0;

    function popcount(n) {
        let count = 0;
        let x = n;
        while (x > 0) {
            count += x & 1;
            x >>= 1;
        }
        return count;
    }

    function sleep(ms) {
        return new Promise((resolve) => setTimeout(resolve, ms));
    }

    function nextAnimationFrame() {
        return new Promise((resolve) => requestAnimationFrame(() => resolve()));
    }

    function setBanner(text) {
        if (!text) {
            statusBanner.hidden = true;
            statusBanner.textContent = "";
        } else {
            statusBanner.textContent = text;
            statusBanner.hidden = false;
        }
    }

    function clearOverlay() {
        overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    }

    async function ensureConfig() {
        if (config) return config;
        const res = await fetch("/scan/config", { cache: "no-store" });
        if (!res.ok) throw new Error(`Failed to load scan config (HTTP ${res.status})`);
        config = await res.json();
        return config;
    }

    async function startCamera() {
        if (stream) return;

        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            const isHttp = window.location.protocol === "http:" && window.location.hostname !== "localhost";
            cameraMessage.textContent = isHttp
                ? "Camera requires HTTPS. Run ./setup_https.sh on the Pi, restart the server, and open https://..."
                : "Camera API is not available in this browser.";
            cameraMessage.hidden = false;
            captureBtn.disabled = true;
            return;
        }

        cameraMessage.textContent = "Starting camera...";
        cameraMessage.hidden = false;

        try {
            stream = await navigator.mediaDevices.getUserMedia({
                video: {
                    facingMode: { ideal: "environment" },
                    width: { ideal: 1280 },
                    height: { ideal: 720 },
                },
                audio: false,
            });
            video.srcObject = stream;
            await video.play();
            cameraMessage.hidden = true;
            captureBtn.disabled = false;
        } catch (err) {
            cameraMessage.textContent = `Camera error: ${err.message}`;
            cameraMessage.hidden = false;
            captureBtn.disabled = true;
        }
    }

    function stopCamera() {
        if (!stream) return;
        for (const track of stream.getTracks()) {
            track.stop();
        }
        stream = null;
        video.srcObject = null;
    }

    async function sendPattern(payload) {
        const res = await fetch("/scan/pattern", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });
        if (!res.ok) {
            const data = await res.json().catch(() => ({}));
            throw new Error(data.error || `Pattern HTTP ${res.status}`);
        }
    }

    function grabFrame(capW, capH) {
        offCtx.drawImage(video, 0, 0, capW, capH);
        const imgData = offCtx.getImageData(0, 0, capW, capH);
        const rgba = imgData.data;
        const n = capW * capH;
        const r = new Uint8Array(n);
        const g = new Uint8Array(n);
        const b = new Uint8Array(n);
        const luma = new Uint8Array(n);
        for (let i = 0, p = 0; i < n; i++, p += 4) {
            const rv = rgba[p];
            const gv = rgba[p + 1];
            const bv = rgba[p + 2];
            r[i] = rv;
            g[i] = gv;
            b[i] = bv;
            luma[i] = (rv * 77 + gv * 150 + bv * 29) >> 8;
        }
        return { channels: [r, g, b], luma, imgData };
    }

    function estimateFrameShift(frameLuma, offLuma, refXs, refYs, refWs, capW, capH) {
        const nRef = refXs.length;
        if (nRef === 0) return [0, 0];

        let bestDx = 0;
        let bestDy = 0;
        let bestScore = -1;

        function evalShift(dx, dy) {
            let score = 0;
            for (let i = 0; i < nRef; i++) {
                const sx = refXs[i] + dx;
                const sy = refYs[i] + dy;
                if (sx >= 0 && sx < capW && sy >= 0 && sy < capH) {
                    const idx = sy * capW + sx;
                    const v = frameLuma[idx] - offLuma[idx];
                    if (v > 0) score += v * refWs[i];
                }
            }
            return score;
        }

        for (let dy = -MAX_SHAKE_SHIFT; dy <= MAX_SHAKE_SHIFT; dy += 2) {
            for (let dx = -MAX_SHAKE_SHIFT; dx <= MAX_SHAKE_SHIFT; dx += 2) {
                const s = evalShift(dx, dy);
                if (s > bestScore) {
                    bestScore = s;
                    bestDx = dx;
                    bestDy = dy;
                }
            }
        }

        const cx = bestDx;
        const cy = bestDy;
        const yMin = Math.max(-MAX_SHAKE_SHIFT, cy - 2);
        const yMax = Math.min(MAX_SHAKE_SHIFT, cy + 2);
        const xMin = Math.max(-MAX_SHAKE_SHIFT, cx - 2);
        const xMax = Math.min(MAX_SHAKE_SHIFT, cx + 2);

        for (let dy = yMin; dy <= yMax; dy++) {
            for (let dx = xMin; dx <= xMax; dx++) {
                const s = evalShift(dx, dy);
                if (s > bestScore) {
                    bestScore = s;
                    bestDx = dx;
                    bestDy = dy;
                }
            }
        }

        return [bestDx, bestDy];
    }

    function estimateShiftField(frameLuma, offLuma, refXs, refYs, refWs, capW, capH) {
        const [gDx, gDy] = estimateFrameShift(frameLuma, offLuma, refXs, refYs, refWs, capW, capH);

        // Refine shift independently in 4 quadrants (+/- 3px around global shift)
        // to compensate for wrist roll, pitch, breathing zoom, and rolling shutter.
        const midX = capW * 0.5;
        const midY = capH * 0.5;
        const qAnchors = [[], [], [], []]; // 0:TL, 1:TR, 2:BL, 3:BR
        for (let i = 0; i < refXs.length; i++) {
            const q = (refYs[i] >= midY ? 2 : 0) + (refXs[i] >= midX ? 1 : 0);
            qAnchors[q].push(i);
        }

        const localShifts = [
            [gDx, gDy],
            [gDx, gDy],
            [gDx, gDy],
            [gDx, gDy],
        ];
        const LOCAL_RADIUS = 3;

        for (let q = 0; q < 4; q++) {
            const idxs = qAnchors[q];
            if (idxs.length < 12) continue;

            let bestDx = gDx;
            let bestDy = gDy;
            let bestScore = -1;

            for (let dy = gDy - LOCAL_RADIUS; dy <= gDy + LOCAL_RADIUS; dy++) {
                for (let dx = gDx - LOCAL_RADIUS; dx <= gDx + LOCAL_RADIUS; dx++) {
                    let score = 0;
                    for (let k = 0; k < idxs.length; k++) {
                        const i = idxs[k];
                        const sx = refXs[i] + dx;
                        const sy = refYs[i] + dy;
                        if (sx >= 0 && sx < capW && sy >= 0 && sy < capH) {
                            const idx = sy * capW + sx;
                            const v = frameLuma[idx] - offLuma[idx];
                            if (v > 0) score += v * refWs[i];
                        }
                    }
                    if (score > bestScore) {
                        bestScore = score;
                        bestDx = dx;
                        bestDy = dy;
                    }
                }
            }
            localShifts[q] = [bestDx, bestDy];
        }

        return localShifts;
    }

    function evalShiftField(field, x, y, capW, capH) {
        // Bilinearly interpolate between the 4 quadrant centers (0.25..0.75 of W/H)
        const u = Math.max(0, Math.min(1, (x / capW - 0.25) * 2));
        const v = Math.max(0, Math.min(1, (y / capH - 0.25) * 2));
        const [dx00, dy00] = field[0];
        const [dx10, dy10] = field[1];
        const [dx01, dy01] = field[2];
        const [dx11, dy11] = field[3];
        const dx = (1 - v) * ((1 - u) * dx00 + u * dx10) + v * ((1 - u) * dx01 + u * dx11);
        const dy = (1 - v) * ((1 - u) * dy00 + u * dy10) + v * ((1 - u) * dy01 + u * dy11);
        return [dx, dy];
    }

    function sampleBilinear(luma, fx, fy, capW, capH) {
        const cx = fx < 0 ? 0 : fx > capW - 1 ? capW - 1 : fx;
        const cy = fy < 0 ? 0 : fy > capH - 1 ? capH - 1 : fy;
        const x0 = Math.floor(cx);
        const y0 = Math.floor(cy);
        const x1 = x0 + 1 < capW ? x0 + 1 : x0;
        const y1 = y0 + 1 < capH ? y0 + 1 : y0;
        const tx = cx - x0;
        const ty = cy - y0;
        const row0 = y0 * capW;
        const row1 = y1 * capW;
        const v00 = luma[row0 + x0];
        const v10 = luma[row0 + x1];
        const v01 = luma[row1 + x0];
        const v11 = luma[row1 + x1];
        return (1 - ty) * ((1 - tx) * v00 + tx * v10) + ty * ((1 - tx) * v01 + tx * v11);
    }

    function selectPeakAnchors(diffBuf, capW, capH, maxAnchors = 300) {
        const peaks = [];
        for (let y = 1; y < capH - 1; y++) {
            const row = y * capW;
            const prevRow = row - capW;
            const nextRow = row + capW;
            for (let x = 1; x < capW - 1; x++) {
                const c = diffBuf[row + x];
                if (c < MIN_ON_DIFF) continue;
                if (
                    c >= diffBuf[prevRow + x - 1] &&
                    c >= diffBuf[prevRow + x] &&
                    c >= diffBuf[prevRow + x + 1] &&
                    c >= diffBuf[row + x - 1] &&
                    c >= diffBuf[row + x + 1] &&
                    c >= diffBuf[nextRow + x - 1] &&
                    c >= diffBuf[nextRow + x] &&
                    c >= diffBuf[nextRow + x + 1]
                ) {
                    peaks.push([c, x, y]);
                }
            }
        }
        peaks.sort((a, b) => b[0] - a[0]);
        const nRef = Math.min(maxAnchors, peaks.length);
        const refXs = new Int32Array(nRef);
        const refYs = new Int32Array(nRef);
        const refWs = new Float32Array(nRef);
        for (let i = 0; i < nRef; i++) {
            refWs[i] = peaks[i][0];
            refXs[i] = peaks[i][1];
            refYs[i] = peaks[i][2];
        }
        return { refXs, refYs, refWs };
    }

    function checkCodeValid(bits, idBits, totalLeds) {
        let ledId = 0;
        for (let b = 0; b < idBits; b++) {
            if (bits[b]) ledId |= 1 << b;
        }
        if (ledId >= totalLeds) return -1;
        if ((popcount(ledId) & 1) !== bits[idBits]) return -1;
        if ((popcount(ledId & 0x55555555) & 1) !== bits[idBits + 1]) return -1;
        if ((popcount(ledId & 0xaaaaaaaa) & 1) !== bits[idBits + 2]) return -1;
        return ledId;
    }

    function decodeCapturedFrames(offLuma, onLuma, bitEntries, capW, capH, totalLeds, idBits, codeBits) {
        // bitEntries[b] = { hiPlane, loPlane, hiLuma, loLuma }
        const nBits = codeBits;
        const nPx = capW * capH;
        const diffBuf = new Int16Array(nPx);
        const activeXs = [];
        const activeYs = [];
        const activeDiffs = [];

        for (let y = 0; y < capH; y++) {
            const rowOff = y * capW;
            for (let x = 0; x < capW; x++) {
                const d = onLuma[rowOff + x] - offLuma[rowOff + x];
                diffBuf[rowOff + x] = d;
                if (d >= MIN_ON_DIFF) {
                    activeXs.push(x);
                    activeYs.push(y);
                    activeDiffs.push(d);
                }
            }
        }

        if (activeXs.length === 0) return [];

        // Select distinct local-maximum LED peaks spread across the whole tree for alignment
        const { refXs, refYs, refWs } = selectPeakAnchors(diffBuf, capW, capH, 300);

        // Align every unique captured frame once with 2x2 local shift field (cache by luma buffer)
        const shiftCache = new Map();
        function getShiftField(frameLuma) {
            if (!shiftCache.has(frameLuma)) {
                shiftCache.set(
                    frameLuma,
                    estimateShiftField(frameLuma, offLuma, refXs, refYs, refWs, capW, capH)
                );
            }
            return shiftCache.get(frameLuma);
        }

        const hiFields = new Array(nBits);
        const loFields = new Array(nBits);
        for (let b = 0; b < nBits; b++) {
            hiFields[b] = getShiftField(bitEntries[b].hiLuma);
            loFields[b] = getShiftField(bitEntries[b].loLuma);
        }

        const sumX = new Float64Array(totalLeds);
        const sumY = new Float64Array(totalLeds);
        const sumX2 = new Float64Array(totalLeds);
        const sumY2 = new Float64Array(totalLeds);
        const sumW = new Float64Array(totalLeds);
        const counts = new Int32Array(totalLeds);
        const bitsBuf = new Uint8Array(nBits);

        for (let i = 0; i < activeXs.length; i++) {
            const x = activeXs[i];
            const y = activeYs[i];
            const diff = activeDiffs[i];

            let weakCount = 0;
            let minConf = 1e9;
            let secondConf = 1e9;
            let weakIdx = 0;

            for (let b = 0; b < nBits; b++) {
                const [dxHi, dyHi] = evalShiftField(hiFields[b], x, y, capW, capH);
                const [dxLo, dyLo] = evalShiftField(loFields[b], x, y, capW, capH);
                const hiVal = sampleBilinear(bitEntries[b].hiPlane, x + dxHi, y + dyHi, capW, capH);
                const loVal = sampleBilinear(bitEntries[b].loPlane, x + dxLo, y + dyLo, capW, capH);
                const delta = hiVal - loVal;
                const conf = Math.abs(delta);
                bitsBuf[b] = delta > 0 ? 1 : 0;

                if (conf < MIN_BIT_DIFF) {
                    weakCount++;
                    if (weakCount > 1) break;
                }
                if (conf < minConf) {
                    secondConf = minConf;
                    minConf = conf;
                    weakIdx = b;
                } else if (conf < secondConf) {
                    secondConf = conf;
                }
            }

            if (weakCount > 1) continue;

            let ledId = checkCodeValid(bitsBuf, idBits, totalLeds);
            if (ledId < 0 && (weakCount === 1 || minConf < 0.6 * secondConf)) {
                bitsBuf[weakIdx] ^= 1;
                ledId = checkCodeValid(bitsBuf, idBits, totalLeds);
            }
            if (ledId < 0) continue;

            sumX[ledId] += x * diff;
            sumY[ledId] += y * diff;
            sumX2[ledId] += x * x * diff;
            sumY2[ledId] += y * y * diff;
            sumW[ledId] += diff;
            counts[ledId] += 1;
        }

        const points = [];
        for (let id = 0; id < totalLeds; id++) {
            if (counts[id] < 1 || sumW[id] <= 0) continue;
            const w = sumW[id];
            const cx = sumX[id] / w;
            const cy = sumY[id] / w;
            if (counts[id] > 1) {
                const varXY = Math.max(0, sumX2[id] / w - cx * cx) + Math.max(0, sumY2[id] / w - cy * cy);
                if (Math.sqrt(varXY) > MAX_CLUSTER_STD) continue;
            }
            points.push([id, Number(cx.toFixed(2)), Number(cy.toFixed(2))]);
        }
        return points;
    }

    function drawDetectionOverlay(onImgData, points, capW, capH) {
        overlayCanvas.width = capW;
        overlayCanvas.height = capH;
        overlayCtx.putImageData(onImgData, 0, 0);

        overlayCtx.fillStyle = "rgba(13, 17, 23, 0.28)";
        overlayCtx.fillRect(0, 0, capW, capH);

        for (const [, px, py] of points) {
            overlayCtx.beginPath();
            overlayCtx.arc(px, py, 4.2, 0, Math.PI * 2);
            overlayCtx.fillStyle = "rgba(63, 185, 80, 0.9)";
            overlayCtx.fill();
            overlayCtx.lineWidth = 1;
            overlayCtx.strokeStyle = "#ffffff";
            overlayCtx.stroke();
        }
    }

    function updateViewsUI() {
        viewsListEl.innerHTML = "";

        for (const view of savedViews) {
            const chip = document.createElement("span");
            chip.className = "scan-view-chip";
            chip.textContent = `View ${view.label} · ${view.points.length} LEDs`;

            const removeBtn = document.createElement("button");
            removeBtn.type = "button";
            removeBtn.className = "scan-view-remove";
            removeBtn.setAttribute("aria-label", `Remove View ${view.label}`);
            removeBtn.textContent = "\u00D7";
            removeBtn.addEventListener("click", () => {
                savedViews = savedViews.filter((v) => v.label !== view.label);
                invalidatePreview();
                updateViewsUI();
            });

            chip.appendChild(removeBtn);
            viewsListEl.appendChild(chip);
        }

        const totalLeds = config ? config.total_leds : 500;
        if (savedViews.length === 0) {
            coverageText.textContent = "Scan from a few different angles around the tree";
        } else if (savedViews.length === 1) {
            coverageText.textContent = `1 view kept (${savedViews[0].points.length} LEDs) — scan from more angles for 3D`;
        } else {
            const seenCounts = new Map();
            for (const v of savedViews) {
                for (const [id] of v.points) {
                    seenCounts.set(id, (seenCounts.get(id) || 0) + 1);
                }
            }
            let multiView = 0;
            for (const c of seenCounts.values()) {
                if (c >= 2) multiView++;
            }
            coverageText.textContent = `${savedViews.length} views · ${multiView} / ${totalLeds} LEDs seen in \u22652 views`;
        }

        resetBtn.hidden = savedViews.length === 0;
        previewBtn.disabled = savedViews.length === 0 || isScanning || isReconstructing;
        saveBtn.disabled = savedViews.length === 0 || isScanning || isReconstructing;
    }

    function invalidatePreview() {
        previewCoords = null;
        previewCard.hidden = true;
    }

    function setReviewMode(active) {
        captureBtn.hidden = active;
        keepBtn.hidden = !active;
        retakeBtn.hidden = !active;
    }

    async function runScanView() {
        if (isScanning || !stream) return;
        const vw = video.videoWidth;
        const vh = video.videoHeight;
        if (!vw || !vh) {
            showToast("Camera is not ready yet.", true);
            return;
        }

        isScanning = true;
        captureBtn.disabled = true;
        previewBtn.disabled = true;
        saveBtn.disabled = true;
        clearOverlay();

        const scale = Math.min(1, MAX_CAPTURE_DIM / Math.max(vw, vh));
        const capW = Math.round(vw * scale);
        const capH = Math.round(vh * scale);
        offscreen.width = capW;
        offscreen.height = capH;

        const brightness = Number(brightnessSlider.value) || 120;
        const settleMs = Number(settleSlider.value) || 160;

        try {
            const cfg = await ensureConfig();
            const seq = cfg.sequence;
            const nBits = cfg.code_bits;

            let offLuma = null;
            let onLuma = null;
            let onImgData = null;
            const bitEntries = Array.from({ length: nBits }, () => ({
                hiPlane: null,
                loPlane: null,
                hiLuma: null,
                loLuma: null,
            }));

            for (let i = 0; i < seq.length; i++) {
                const step = seq[i];
                setBanner(`Hold steady · ${i + 1} / ${seq.length}`);

                await sendPattern({ ...step, brightness });
                await sleep(settleMs);
                await nextAnimationFrame();

                const frame = grabFrame(capW, capH);
                if (step.kind === "off") {
                    offLuma = frame.luma;
                } else if (step.kind === "on") {
                    onLuma = frame.luma;
                    onImgData = frame.imgData;
                } else if (step.kind === "rgb_bit") {
                    for (let ch = 0; ch < step.bits.length; ch++) {
                        const bitIdx = step.bits[ch];
                        if (step.value === 1) {
                            bitEntries[bitIdx].hiPlane = frame.channels[ch];
                            bitEntries[bitIdx].hiLuma = frame.luma;
                        } else {
                            bitEntries[bitIdx].loPlane = frame.channels[ch];
                            bitEntries[bitIdx].loLuma = frame.luma;
                        }
                    }
                } else if (step.kind === "bit") {
                    if (step.value === 1) {
                        bitEntries[step.bit].hiPlane = frame.luma;
                        bitEntries[step.bit].hiLuma = frame.luma;
                    } else {
                        bitEntries[step.bit].loPlane = frame.luma;
                        bitEntries[step.bit].loLuma = frame.luma;
                    }
                }
            }

            setBanner("Decoding LEDs...");
            const points = decodeCapturedFrames(
                offLuma,
                onLuma,
                bitEntries,
                capW,
                capH,
                cfg.total_leds,
                cfg.id_bits,
                cfg.code_bits
            );

            drawDetectionOverlay(onImgData, points, capW, capH);
            pendingView = { width: capW, height: capH, points };

            if (savedViews.length === 0) {
                setBanner(`Detected ${points.length} LEDs — Keep or Retake`);
            } else {
                const seenBefore = new Set();
                for (const v of savedViews) {
                    for (const [id] of v.points) seenBefore.add(id);
                }
                let sharedCount = 0;
                for (const [id] of points) {
                    if (seenBefore.has(id)) sharedCount++;
                }
                const newCount = points.length - sharedCount;
                setBanner(`Detected ${points.length} LEDs (${newCount} new · ${sharedCount} shared) — Keep or Retake`);
            }
            setReviewMode(true);
        } catch (err) {
            clearOverlay();
            setBanner("");
            showToast(`Scan failed: ${err.message}`, true);
        } finally {
            sendPattern({ kind: "off" }).catch(() => {});
            isScanning = false;
            captureBtn.disabled = !stream;
            updateViewsUI();
        }
    }

    function computePreviewBounds(rawCoords) {
        const ys = rawCoords.map((c) => c[2]).sort((a, b) => a - b);
        const rs = rawCoords.map((c) => Math.hypot(c[1], c[3])).sort((a, b) => a - b);
        const yMin = ys[Math.floor(ys.length * 0.02)] ?? -1;
        const yMax = ys[Math.min(ys.length - 1, Math.floor(ys.length * 0.98))] ?? 1;
        const p95Idx = Math.min(rs.length - 1, Math.floor(rs.length * 0.95));
        const r95 = rs[p95Idx] || 1;
        return { yMin, yMax, r95 };
    }

    function renderPreview() {
        if (!previewCoords || !previewCoords.length) return;

        const rect = previewCanvas.getBoundingClientRect();
        if (rect.width === 0 || rect.height === 0) return;

        const dpr = window.devicePixelRatio || 1;
        const w = rect.width;
        const h = rect.height;
        previewCanvas.width = Math.round(w * dpr);
        previewCanvas.height = Math.round(h * dpr);
        previewCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
        previewCtx.clearRect(0, 0, w, h);

        const rad = (previewAngleDeg * Math.PI) / 180;
        const cos = Math.cos(rad);
        const sin = Math.sin(rad);

        const padY = h * 0.08;
        const usableH = h - 2 * padY;
        const ySpan = previewBounds.yMax - previewBounds.yMin || 1;
        const maxHalfW = Math.min(w * 0.42, usableH * 0.44);

        const projected = previewCoords.map(([id, x, y, z]) => {
            const rx = x * cos - z * sin;
            const rz = x * sin + z * cos;
            const sx = w / 2 + (rx / previewBounds.r95) * maxHalfW;
            const sy = h - padY - ((y - previewBounds.yMin) / ySpan) * usableH;
            const t = (y - previewBounds.yMin) / ySpan;
            return { id, sx, sy, rz, t };
        });

        projected.sort((a, b) => a.rz - b.rz);
        const depthThreshold = -0.08 * previewBounds.r95;

        for (const pt of projected) {
            const isFront = pt.rz >= depthThreshold;
            const hue = Math.round(130 + pt.t * 95);
            const alpha = isFront ? 0.92 : 0.35;
            previewCtx.beginPath();
            previewCtx.arc(pt.sx, pt.sy, isFront ? 3.5 : 2.2, 0, Math.PI * 2);
            previewCtx.fillStyle = `hsla(${hue}, 85%, 62%, ${alpha})`;
            previewCtx.fill();
        }
    }

    async function runReconstruct(shouldSave) {
        if (isReconstructing || savedViews.length === 0) return;
        isReconstructing = true;
        previewBtn.disabled = true;
        saveBtn.disabled = true;

        const activeBtn = shouldSave ? saveBtn : previewBtn;
        const origLabel = activeBtn.textContent;
        activeBtn.classList.add("is-loading");
        activeBtn.textContent = shouldSave ? "Reconstructing & Saving..." : "Reconstructing 3D...";

        try {
            const res = await fetch("/scan/reconstruct", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    views: savedViews.map((v) => ({
                        width: v.width,
                        height: v.height,
                        points: v.points,
                    })),
                    save: shouldSave,
                }),
            });
            const data = await res.json().catch(() => ({}));
            if (!res.ok) {
                throw new Error(data.error || `HTTP ${res.status}`);
            }

            previewCoords = data.coords || [];
            if (previewCoords.length > 0) {
                previewBounds = computePreviewBounds(previewCoords);
                previewCard.hidden = false;
                previewStats.textContent =
                    `${data.mapped_leds}/${data.total_leds} LEDs · ` +
                    `${data.num_views_used}/${data.num_views_total} views · ` +
                    `err ${data.median_reprojection_error_px}px`;
                requestAnimationFrame(renderPreview);
            }

            if (shouldSave) {
                const backupNote = data.backup_path ? " (previous map backed up)" : "";
                showToast(`Saved ${data.mapped_leds} LED coordinates${backupNote}!`);
                if (onCoordsSaved) onCoordsSaved();
            } else {
                showToast(`Reconstructed ${data.mapped_leds} LEDs — inspect preview or save.`);
            }
        } catch (err) {
            showToast(`Reconstruction failed: ${err.message}`, true);
        } finally {
            activeBtn.classList.remove("is-loading");
            activeBtn.textContent = origLabel;
            isReconstructing = false;
            updateViewsUI();
        }
    }

    captureBtn.addEventListener("click", runScanView);

    keepBtn.addEventListener("click", () => {
        if (pendingView) {
            savedViews.push({ ...pendingView, label: nextViewNum++ });
            pendingView = null;
            invalidatePreview();
        }
        clearOverlay();
        setBanner("");
        setReviewMode(false);
        updateViewsUI();
    });

    retakeBtn.addEventListener("click", () => {
        pendingView = null;
        clearOverlay();
        setBanner("");
        setReviewMode(false);
    });

    resetBtn.addEventListener("click", () => {
        savedViews = [];
        nextViewNum = 1;
        pendingView = null;
        invalidatePreview();
        clearOverlay();
        setBanner("");
        setReviewMode(false);
        updateViewsUI();
    });

    previewBtn.addEventListener("click", () => runReconstruct(false));
    saveBtn.addEventListener("click", () => runReconstruct(true));

    rotateSlider.addEventListener("input", () => {
        previewAngleDeg = Number(rotateSlider.value);
        rotateValue.textContent = `${previewAngleDeg}\u00B0`;
        renderPreview();
    });

    brightnessSlider.addEventListener("input", () => {
        brightnessValue.textContent = brightnessSlider.value;
    });

    settleSlider.addEventListener("input", () => {
        settleValue.textContent = `${settleSlider.value}ms`;
    });

    window.addEventListener("resize", () => {
        if (previewCoords && !previewCard.hidden) renderPreview();
    });

    return {
        activate() {
            ensureConfig().then(updateViewsUI).catch(() => {});
            startCamera();
        },
        deactivate() {
            stopCamera();
        },
    };
};
