window.createTreeScanner = function createTreeScanner({ showToast, onCoordsSaved }) {
    const MAX_CAPTURE_DIM = 768;
    const MIN_ON_DIFF = 10;
    const MIN_BIT_DIFF = 3.0;
    const CLUSTER_RADIUS = 10;
    const MAX_SHAKE_SHIFT = 85;
    const SEARCH_STEP_RADIUS = 28;
    const ON_WARMUP_MS = 320;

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

    const modeRadios = Array.from(document.querySelectorAll('input[name="scan-mode"]'));
    const brightnessSlider = document.getElementById("scan-brightness-slider");
    const brightnessValue = document.getElementById("scan-brightness-value");
    const settleSlider = document.getElementById("scan-settle-slider");
    const settleValue = document.getElementById("scan-settle-value");
    const remoteToggle = document.getElementById("scan-remote-toggle");
    const remoteStatusEl = document.getElementById("scan-remote-status");

    const offscreen = document.createElement("canvas");
    const offCtx = offscreen.getContext("2d", { willReadFrequently: true });

    let stream = null;
    let config = null;
    let configMode = null;
    let isScanning = false;
    let isReconstructing = false;
    let remotePollTimer = null;
    let wakeLock = null;
    let pendingView = null;
    let savedViews = [];
    let nextViewNum = 1;
    let previewCoords = null;
    let previewBounds = { yMin: -1, yMax: 1, r95: 1 };
    let previewAngleDeg = 0;

    function popcount(n) {
        let count = 0;
        let x = n >>> 0;
        while (x > 0) {
            count += x & 1;
            x >>>= 1;
        }
        return count;
    }

    function sleep(ms) {
        return new Promise((resolve) => setTimeout(resolve, ms));
    }

    function waitForFreshVideoFrame(timeoutMs = 70) {
        return new Promise((resolve) => {
            let done = false;
            const finish = () => {
                if (!done) {
                    done = true;
                    resolve();
                }
            };
            const timer = setTimeout(finish, timeoutMs);
            if (typeof video.requestVideoFrameCallback === "function") {
                video.requestVideoFrameCallback(() => {
                    clearTimeout(timer);
                    finish();
                });
            } else {
                requestAnimationFrame(() => {
                    clearTimeout(timer);
                    finish();
                });
            }
        });
    }

    function getSelectedMode() {
        const checked = modeRadios.find((r) => r.checked);
        return checked ? checked.value : "mono";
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
        const mode = getSelectedMode();
        if (config && configMode === mode) return config;
        const res = await fetch(`/scan/config?mode=${encodeURIComponent(mode)}`, { cache: "no-store" });
        if (!res.ok) throw new Error(`Failed to load scan config (HTTP ${res.status})`);
        config = await res.json();
        configMode = mode;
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
            // Request 4:3 aspect to preserve full smartphone sensor FOV (no 16:9 crop)
            stream = await navigator.mediaDevices.getUserMedia({
                video: {
                    facingMode: { ideal: "environment" },
                    width: { ideal: 960 },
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

    function extractCanvasBuffers(capW, capH, keepRgba) {
        const imgData = offCtx.getImageData(0, 0, capW, capH);
        const rgba = imgData.data;
        const n = capW * capH;
        const r = new Uint8Array(n);
        const g = new Uint8Array(n);
        const b = new Uint8Array(n);
        const luma = new Float32Array(n);
        const maxRgb = new Float32Array(n);
        for (let i = 0, p = 0; i < n; i++, p += 4) {
            const rv = rgba[p];
            const gv = rgba[p + 1];
            const bv = rgba[p + 2];
            r[i] = rv;
            g[i] = gv;
            b[i] = bv;
            luma[i] = 0.299 * rv + 0.587 * gv + 0.114 * bv;
            maxRgb[i] = rv >= gv ? (rv >= bv ? rv : bv) : gv >= bv ? gv : bv;
        }
        return { channels: [r, g, b], luma, maxRgb, imgData: keepRgba ? imgData : null };
    }

    // -----------------------------------------------------------------------
    // High-pass filtering, NMS peak anchors, and 2D IRLS Affine Stabilization
    // -----------------------------------------------------------------------

    function boxBlur2D(img, capW, capH, radius) {
        const stride = capW + 1;
        const sat = new Float64Array(stride * (capH + 1));

        for (let y = 0; y < capH; y++) {
            let rowSum = 0;
            const srcRow = y * capW;
            const dstRow = (y + 1) * stride;
            const prevRow = y * stride;
            for (let x = 0; x < capW; x++) {
                rowSum += img[srcRow + x];
                sat[dstRow + x + 1] = sat[prevRow + x + 1] + rowSum;
            }
        }

        const out = new Float32Array(capW * capH);
        for (let y = 0; y < capH; y++) {
            const y0 = y - radius < 0 ? 0 : y - radius;
            const y1 = y + radius + 1 > capH ? capH : y + radius + 1;
            const hSpan = y1 - y0;
            const r0 = y0 * stride;
            const r1 = y1 * stride;
            const outRow = y * capW;
            for (let x = 0; x < capW; x++) {
                const x0 = x - radius < 0 ? 0 : x - radius;
                const x1 = x + radius + 1 > capW ? capW : x + radius + 1;
                const sum = sat[r1 + x1] - sat[r0 + x1] - sat[r1 + x0] + sat[r0 + x0];
                out[outRow + x] = sum / (hSpan * (x1 - x0));
            }
        }
        return out;
    }

    function highpassFrame(img, capW, capH, radius = 10, bgWeight = 0.85) {
        const blur = boxBlur2D(img, capW, capH, radius);
        const out = new Float32Array(img.length);
        for (let i = 0; i < img.length; i++) {
            const v = img[i] - bgWeight * blur[i];
            out[i] = v > 0 ? v : 0;
        }
        return out;
    }

    function selectPeakAnchors(hpImg, capW, capH, minProminence, maxAnchors = 280, nmsRadius = 6) {
        const candidates = [];
        for (let y = 1; y < capH - 1; y++) {
            const row = y * capW;
            const prev = row - capW;
            const next = row + capW;
            for (let x = 1; x < capW - 1; x++) {
                const c = hpImg[row + x];
                if (c < minProminence) continue;
                if (
                    c >= hpImg[prev + x - 1] &&
                    c >= hpImg[prev + x] &&
                    c >= hpImg[prev + x + 1] &&
                    c >= hpImg[row + x - 1] &&
                    c >= hpImg[row + x + 1] &&
                    c >= hpImg[next + x - 1] &&
                    c >= hpImg[next + x] &&
                    c >= hpImg[next + x + 1]
                ) {
                    candidates.push([c, x, y]);
                }
            }
        }

        candidates.sort((a, b) => b[0] - a[0]);
        const radSq = nmsRadius * nmsRadius;
        const keptX = [];
        const keptY = [];
        const keptW = [];

        for (let i = 0; i < candidates.length; i++) {
            const [w, x, y] = candidates[i];
            let tooClose = false;
            for (let k = 0; k < keptX.length; k++) {
                const dx = x - keptX[k];
                const dy = y - keptY[k];
                if (dx * dx + dy * dy < radSq) {
                    tooClose = true;
                    break;
                }
            }
            if (tooClose) continue;
            keptX.push(x);
            keptY.push(y);
            keptW.push(w);
            if (keptX.length >= maxAnchors) break;
        }

        return {
            refXs: Int32Array.from(keptX),
            refYs: Int32Array.from(keptY),
            refWs: Float32Array.from(keptW),
        };
    }

    function solve3x3(M, rhs) {
        // Solve 3x3 symmetric/general linear system via Gaussian elimination with partial pivoting
        const a = [
            [M[0], M[1], M[2], rhs[0]],
            [M[3], M[4], M[5], rhs[1]],
            [M[6], M[7], M[8], rhs[2]],
        ];
        for (let col = 0; col < 3; col++) {
            let piv = col;
            for (let r = col + 1; r < 3; r++) {
                if (Math.abs(a[r][col]) > Math.abs(a[piv][col])) piv = r;
            }
            if (Math.abs(a[piv][col]) < 1e-8) return null;
            if (piv !== col) {
                const tmp = a[col];
                a[col] = a[piv];
                a[piv] = tmp;
            }
            const div = a[col][col];
            for (let c = col; c < 4; c++) a[col][c] /= div;
            for (let r = 0; r < 3; r++) {
                if (r === col) continue;
                const factor = a[r][col];
                for (let c = col; c < 4; c++) a[r][c] -= factor * a[col][c];
            }
        }
        return [a[0][3], a[1][3], a[2][3]];
    }

    function estimateAffineTransform(hpFrame, refXs, refYs, refWs, capW, capH, seedDx, seedDy) {
        const nRef = refXs.length;
        if (nRef === 0) {
            return { affine: [1, 0, 0, 0, 1, 0], centerDx: 0, centerDy: 0 };
        }

        const sqrtW = new Float32Array(nRef);
        for (let i = 0; i < nRef; i++) sqrtW[i] = Math.sqrt(Math.max(1, refWs[i]));

        const sDx = Math.max(-MAX_SHAKE_SHIFT, Math.min(MAX_SHAKE_SHIFT, Math.round(seedDx)));
        const sDy = Math.max(-MAX_SHAKE_SHIFT, Math.min(MAX_SHAKE_SHIFT, Math.round(seedDy)));

        const hpCoarse = boxBlur2D(hpFrame, capW, capH, 1);
        let bestDx = sDx;
        let bestDy = sDy;
        let bestScore = -1;

        function evalShift(dx, dy) {
            let score = 0;
            for (let i = 0; i < nRef; i++) {
                const sx = refXs[i] + dx;
                const sy = refYs[i] + dy;
                if (sx >= 0 && sx < capW && sy >= 0 && sy < capH) {
                    score += hpCoarse[sy * capW + sx] * sqrtW[i];
                }
            }
            const ddx = dx - seedDx;
            const ddy = dy - seedDy;
            return score / (1.0 + 0.0003 * (ddx * ddx + ddy * ddy));
        }

        const yLo = Math.max(-MAX_SHAKE_SHIFT, sDy - SEARCH_STEP_RADIUS);
        const yHi = Math.min(MAX_SHAKE_SHIFT, sDy + SEARCH_STEP_RADIUS);
        const xLo = Math.max(-MAX_SHAKE_SHIFT, sDx - SEARCH_STEP_RADIUS);
        const xHi = Math.min(MAX_SHAKE_SHIFT, sDx + SEARCH_STEP_RADIUS);

        for (let dy = yLo; dy <= yHi; dy += 2) {
            for (let dx = xLo; dx <= xHi; dx += 2) {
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
        for (let dy = Math.max(-MAX_SHAKE_SHIFT, cy - 2); dy <= Math.min(MAX_SHAKE_SHIFT, cy + 2); dy++) {
            for (let dx = Math.max(-MAX_SHAKE_SHIFT, cx - 2); dx <= Math.min(MAX_SHAKE_SHIFT, cx + 2); dx++) {
                const s = evalShift(dx, dy);
                if (s > bestScore) {
                    bestScore = s;
                    bestDx = dx;
                    bestDy = dy;
                }
            }
        }

        let affine = [1, 0, bestDx, 0, 1, bestDy];

        // Sub-pixel IRLS 2D affine refinement against lit anchor peaks
        for (const localR of [7, 3]) {
            const srcX = [];
            const srcY = [];
            const dstX = [];
            const dstY = [];

            for (let i = 0; i < nRef; i++) {
                const rx = refXs[i];
                const ry = refYs[i];
                const px = Math.round(affine[0] * rx + affine[1] * ry + affine[2]);
                const py = Math.round(affine[3] * rx + affine[4] * ry + affine[5]);
                const x0 = Math.max(1, px - localR);
                const x1 = Math.min(capW - 2, px + localR);
                const y0 = Math.max(1, py - localR);
                const y1 = Math.min(capH - 2, py + localR);
                if (x0 > x1 || y0 > y1) continue;

                let mx = x0;
                let my = y0;
                let peakVal = -1;
                for (let yy = y0; yy <= y1; yy++) {
                    const row = yy * capW;
                    for (let xx = x0; xx <= x1; xx++) {
                        const v = hpFrame[row + xx];
                        if (v > peakVal) {
                            peakVal = v;
                            mx = xx;
                            my = yy;
                        }
                    }
                }

                if (peakVal < Math.max(5.0, 0.25 * refWs[i])) continue;

                // 3x3 sub-pixel centroid
                let wSum = 0;
                let wxSum = 0;
                let wySum = 0;
                for (let yy = my - 1; yy <= my + 1; yy++) {
                    const row = yy * capW;
                    for (let xx = mx - 1; xx <= mx + 1; xx++) {
                        const v = hpFrame[row + xx];
                        wSum += v;
                        wxSum += xx * v;
                        wySum += yy * v;
                    }
                }
                if (wSum <= 1e-6) continue;

                srcX.push(rx);
                srcY.push(ry);
                dstX.push(wxSum / wSum);
                dstY.push(wySum / wSum);
            }

            const m = srcX.length;
            if (m < 12) break;

            const weights = new Float64Array(m).fill(1.0);
            let cand = affine;
            let ok = true;

            for (let iter = 0; iter < 3; iter++) {
                const ATA = [0, 0, 0, 0, 0, 0, 0, 0, 0];
                const rhsX = [0, 0, 0];
                const rhsY = [0, 0, 0];

                for (let k = 0; k < m; k++) {
                    const w = weights[k];
                    const x = srcX[k];
                    const y = srcY[k];
                    const wx = w * x;
                    const wy = w * y;
                    ATA[0] += wx * x;
                    ATA[1] += wx * y;
                    ATA[2] += wx;
                    ATA[4] += wy * y;
                    ATA[5] += wy;
                    ATA[8] += w;

                    rhsX[0] += wx * dstX[k];
                    rhsX[1] += wy * dstX[k];
                    rhsX[2] += w * dstX[k];
                    rhsY[0] += wx * dstY[k];
                    rhsY[1] += wy * dstY[k];
                    rhsY[2] += w * dstY[k];
                }
                ATA[3] = ATA[1];
                ATA[6] = ATA[2];
                ATA[7] = ATA[5];

                const solX = solve3x3(ATA, rhsX);
                const solY = solve3x3(ATA, rhsY);
                if (!solX || !solY) {
                    ok = false;
                    break;
                }
                cand = [solX[0], solX[1], solX[2], solY[0], solY[1], solY[2]];

                for (let k = 0; k < m; k++) {
                    const ex = cand[0] * srcX[k] + cand[1] * srcY[k] + cand[2] - dstX[k];
                    const ey = cand[3] * srcX[k] + cand[4] * srcY[k] + cand[5] - dstY[k];
                    const err = Math.hypot(ex, ey);
                    weights[k] = err <= 1.5 ? 1.0 : 1.5 / err;
                }
            }

            if (ok) {
                const det = cand[0] * cand[4] - cand[1] * cand[3];
                if (det >= 0.88 && det <= 1.12 && Math.abs(cand[1]) <= 0.22 && Math.abs(cand[3]) <= 0.22) {
                    affine = cand;
                }
            }
        }

        const midX = capW * 0.5;
        const midY = capH * 0.5;
        const centerDx = affine[0] * midX + affine[1] * midY + affine[2] - midX;
        const centerDy = affine[3] * midX + affine[4] * midY + affine[5] - midY;
        return { affine, centerDx, centerDy };
    }

    function sampleBilinear(plane, fx, fy, capW, capH) {
        const cx = fx < 0 ? 0 : fx > capW - 1.001 ? capW - 1.001 : fx;
        const cy = fy < 0 ? 0 : fy > capH - 1.001 ? capH - 1.001 : fy;
        const x0 = cx | 0;
        const y0 = cy | 0;
        const tx = cx - x0;
        const ty = cy - y0;
        const row0 = y0 * capW;
        const row1 = row0 + capW;
        const v00 = plane[row0 + x0];
        const v10 = plane[row0 + x0 + 1];
        const v01 = plane[row1 + x0];
        const v11 = plane[row1 + x0 + 1];
        return (1 - ty) * ((1 - tx) * v00 + tx * v10) + ty * ((1 - tx) * v01 + tx * v11);
    }

    function sampleAffineSmooth(plane, x, y, affine, capW, capH) {
        const fx = affine[0] * x + affine[1] * y + affine[2];
        const fy = affine[3] * x + affine[4] * y + affine[5];
        const s = 0.8;
        return (
            4 * sampleBilinear(plane, fx, fy, capW, capH) +
            sampleBilinear(plane, fx - s, fy, capW, capH) +
            sampleBilinear(plane, fx + s, fy, capW, capH) +
            sampleBilinear(plane, fx, fy - s, capW, capH) +
            sampleBilinear(plane, fx, fy + s, capW, capH)
        ) * 0.125;
    }

    function sampleOffMax3x3(offLuma, x, y, affine, capW, capH) {
        const fx = Math.round(affine[0] * x + affine[1] * y + affine[2]);
        const fy = Math.round(affine[3] * x + affine[4] * y + affine[5]);
        let maxVal = 0;
        for (let dy = -1; dy <= 1; dy++) {
            const yy = fy + dy < 0 ? 0 : fy + dy >= capH ? capH - 1 : fy + dy;
            const row = yy * capW;
            for (let dx = -1; dx <= 1; dx++) {
                const xx = fx + dx < 0 ? 0 : fx + dx >= capW ? capW - 1 : fx + dx;
                const v = offLuma[row + xx];
                if (v > maxVal) maxVal = v;
            }
        }
        return maxVal;
    }

    function decodeCapturedFrames(
        onLuma,
        offLuma,
        orderedFrames,
        bitEntries,
        capW,
        capH,
        totalLeds,
        idBits,
        codeBits
    ) {
        // 1. Extract NMS LED peak anchors from high-pass filtered ON frame
        const hpOn = highpassFrame(onLuma, capW, capH, 10, 0.85);
        const { refXs, refYs, refWs } = selectPeakAnchors(hpOn, capW, capH, 8.0, 280, 6);

        // 2. Track every captured bit frame sequentially in temporal order
        const affineMap = new Map();
        let seedDx = 0;
        let seedDy = 0;
        let lastAffine = [1, 0, 0, 0, 1, 0];

        for (const frameLuma of orderedFrames) {
            if (affineMap.has(frameLuma)) continue;
            const hpF = highpassFrame(frameLuma, capW, capH, 10, 0.85);
            const res = estimateAffineTransform(hpF, refXs, refYs, refWs, capW, capH, seedDx, seedDy);
            affineMap.set(frameLuma, res.affine);
            seedDx = res.centerDx;
            seedDy = res.centerDy;
            lastAffine = res.affine;
        }

        // 3. Build aligned ON - OFF difference & high-pass prominence map
        const nPx = capW * capH;
        const rawDiff = new Float32Array(nPx);
        for (let y = 0; y < capH; y++) {
            const row = y * capW;
            for (let x = 0; x < capW; x++) {
                const offVal = sampleOffMax3x3(offLuma, x, y, lastAffine, capW, capH);
                const d = onLuma[row + x] - offVal;
                rawDiff[row + x] = d > 0 ? d : 0;
            }
        }
        const hpDiff = highpassFrame(rawDiff, capW, capH, 10, 0.85);
        const minHp = Math.max(5.0, MIN_ON_DIFF * 0.55);

        const activeXs = [];
        const activeYs = [];
        const activeWeights = [];
        for (let y = 0; y < capH; y++) {
            const row = y * capW;
            for (let x = 0; x < capW; x++) {
                const idx = row + x;
                if (rawDiff[idx] >= MIN_ON_DIFF && hpDiff[idx] >= minHp) {
                    activeXs.push(x);
                    activeYs.push(y);
                    activeWeights.push(hpDiff[idx]);
                }
            }
        }

        if (activeXs.length === 0) return [];

        const hiAffines = new Array(codeBits);
        const loAffines = new Array(codeBits);
        for (let b = 0; b < codeBits; b++) {
            hiAffines[b] = affineMap.get(bitEntries[b].hiLuma) || [1, 0, 0, 0, 1, 0];
            loAffines[b] = affineMap.get(bitEntries[b].loLuma) || [1, 0, 0, 0, 1, 0];
        }

        // 4. Per-pixel parity-checked decoding into per-LED hit lists
        const hitsById = Array.from({ length: totalLeds }, () => []);
        const deltasBuf = new Float32Array(codeBits);
        const absBuf = new Float32Array(codeBits);

        for (let i = 0; i < activeXs.length; i++) {
            const x = activeXs[i];
            const y = activeYs[i];
            const weight = activeWeights[i];

            let minConf = 1e9;
            for (let b = 0; b < codeBits; b++) {
                const hiVal = sampleAffineSmooth(bitEntries[b].hiPlane, x, y, hiAffines[b], capW, capH);
                const loVal = sampleAffineSmooth(bitEntries[b].loPlane, x, y, loAffines[b], capW, capH);
                const d = hiVal - loVal;
                const ad = Math.abs(d);
                deltasBuf[b] = d;
                absBuf[b] = ad;
                if (ad < minConf) minConf = ad;
            }

            if (minConf < MIN_BIT_DIFF) continue;

            // Relative confidence guard against washed/mixed overlap pixels
            const sortedAbs = Array.from(absBuf).sort((a, b) => a - b);
            const medConf = sortedAbs[codeBits >> 1];
            if (minConf < 0.10 * medConf) continue;

            let ledId = 0;
            for (let b = 0; b < idBits; b++) {
                if (deltasBuf[b] > 0) ledId |= 1 << b;
            }
            if (ledId >= totalLeds) continue;

            const parityBit = deltasBuf[idBits] > 0 ? 1 : 0;
            if ((popcount(ledId) & 1) !== parityBit) continue;

            hitsById[ledId].push([x, y, weight]);
        }

        // 5. Dominant spatial cluster extraction per LED ID (immune to isolated stray halo pixels)
        const radSq = CLUSTER_RADIUS * CLUSTER_RADIUS;
        const points = [];

        for (let id = 0; id < totalLeds; id++) {
            const hits = hitsById[id];
            if (hits.length === 0) continue;

            let bestIdx = 0;
            let bestW = -1;
            let totalW = 0;
            for (let k = 0; k < hits.length; k++) {
                const w = hits[k][2];
                totalW += w;
                if (w > bestW) {
                    bestW = w;
                    bestIdx = k;
                }
            }

            const bx = hits[bestIdx][0];
            const by = hits[bestIdx][1];
            let sumX = 0;
            let sumY = 0;
            let inW = 0;
            let inCount = 0;

            for (let k = 0; k < hits.length; k++) {
                const [hx, hy, hw] = hits[k];
                const dx = hx - bx;
                const dy = hy - by;
                if (dx * dx + dy * dy <= radSq) {
                    sumX += hx * hw;
                    sumY += hy * hw;
                    inW += hw;
                    inCount++;
                }
            }

            if (inCount === 0 || inW <= 0) continue;
            if (inCount === 1 && bestW < 22.0) continue;
            if (inW < 0.65 * totalW) continue;

            points.push([id, Number((sumX / inW).toFixed(2)), Number((sumY / inW).toFixed(2))]);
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
            overlayCtx.arc(px, py, 4.0, 0, Math.PI * 2);
            overlayCtx.fillStyle = "rgba(63, 185, 80, 0.92)";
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

        const brightness = Number(brightnessSlider.value) || 130;
        const settleMs = Number(settleSlider.value) || 130;

        try {
            const cfg = await ensureConfig();
            const seq = cfg.sequence;
            const nBits = cfg.code_bits;

            let offLuma = null;
            let onLuma = null;
            let onImgData = null;
            const orderedBitLumas = [];
            const bitEntries = Array.from({ length: nBits }, () => ({
                hiPlane: null,
                loPlane: null,
                hiLuma: null,
                loLuma: null,
            }));

            // Kick off step 0 (ON) with an extra warm-up so phone auto-exposure
            // locks onto the lit tree and thumb-tap shake settles before frame 0.
            let pendingReq = sendPattern({ ...seq[0], brightness });

            for (let i = 0; i < seq.length; i++) {
                const step = seq[i];
                setBanner(`Hold steady · ${i + 1} / ${seq.length}`);

                await pendingReq;
                const waitMs = i === 0 ? Math.max(ON_WARMUP_MS, settleMs * 2) : settleMs;
                await sleep(waitMs);
                await waitForFreshVideoFrame();

                // Snapshot current video frame to GPU canvas immediately (<1ms),
                // then pipeline the next network request while CPU extracts pixels!
                offCtx.drawImage(video, 0, 0, capW, capH);
                pendingReq = i + 1 < seq.length ? sendPattern({ ...seq[i + 1], brightness }) : null;

                const frame = extractCanvasBuffers(capW, capH, step.kind === "on");
                const alignPlane = cfg.mode === "rgb" ? frame.maxRgb : frame.luma;
                if (step.kind === "on") {
                    onLuma = alignPlane;
                    onImgData = frame.imgData;
                } else if (step.kind === "off") {
                    offLuma = alignPlane;
                } else if (step.kind === "rgb_bit") {
                    orderedBitLumas.push(alignPlane);
                    for (let ch = 0; ch < step.bits.length; ch++) {
                        const bitIdx = step.bits[ch];
                        if (step.value === 1) {
                            bitEntries[bitIdx].hiPlane = frame.channels[ch];
                            bitEntries[bitIdx].hiLuma = alignPlane;
                        } else {
                            bitEntries[bitIdx].loPlane = frame.channels[ch];
                            bitEntries[bitIdx].loLuma = alignPlane;
                        }
                    }
                } else if (step.kind === "bit") {
                    orderedBitLumas.push(alignPlane);
                    if (step.value === 1) {
                        bitEntries[step.bit].hiPlane = frame.luma;
                        bitEntries[step.bit].hiLuma = alignPlane;
                    } else {
                        bitEntries[step.bit].loPlane = frame.luma;
                        bitEntries[step.bit].loLuma = alignPlane;
                    }
                }
            }

            setBanner("Aligning & decoding LEDs...");
            await sleep(0); // let banner repaint before CPU work

            const points = decodeCapturedFrames(
                onLuma,
                offLuma,
                orderedBitLumas,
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

    for (const radio of modeRadios) {
        radio.addEventListener("change", () => {
            config = null;
            ensureConfig().catch(() => {});
        });
    }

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

    async function requestWakeLock() {
        if (!("wakeLock" in navigator)) return;
        try {
            wakeLock = await navigator.wakeLock.request("screen");
        } catch (_) {
            wakeLock = null;
        }
    }

    function releaseWakeLock() {
        if (wakeLock) {
            wakeLock.release().catch(() => {});
            wakeLock = null;
        }
    }

    function canvasToBlob(canvas, format, quality) {
        return new Promise((resolve, reject) => {
            canvas.toBlob(
                (blob) => {
                    if (blob) resolve(blob);
                    else reject(new Error("canvas.toBlob returned null"));
                },
                format,
                quality
            );
        });
    }

    async function executeRemoteRecipe(cmd) {
        if (isScanning) return;
        if (!stream || video.videoWidth === 0) {
            await startCamera();
            if (!stream || video.videoWidth === 0) {
                await fetch(`/scan/debug/finish/${encodeURIComponent(cmd.run_id)}`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ status: "error", error: "camera not ready" }),
                }).catch(() => {});
                return;
            }
        }

        isScanning = true;
        captureBtn.disabled = true;
        const runId = cmd.run_id;
        const steps = Array.isArray(cmd.steps) ? cmd.steps : [];
        const settleMs = Number(cmd.settle_ms ?? 130);
        const warmupMs = Number(cmd.warmup_ms ?? 320);
        const maxDim = Number(cmd.max_dim ?? MAX_CAPTURE_DIM);
        const format = cmd.format || "image/jpeg";
        const quality = Number(cmd.quality ?? 0.92);
        const turnOff = cmd.turn_off !== false;

        const vw = video.videoWidth;
        const vh = video.videoHeight;
        const scale = Math.min(1, maxDim / Math.max(vw, vh));
        const capW = Math.round(vw * scale);
        const capH = Math.round(vh * scale);
        offscreen.width = capW;
        offscreen.height = capH;

        const captured = [];
        const timings = [];
        const tStart = performance.now();

        try {
            for (let i = 0; i < steps.length; i++) {
                const step = steps[i];
                const label = step.label || `step_${String(i).padStart(3, "0")}`;
                const msg = `Remote Lab [${runId}]: capture ${i + 1}/${steps.length} (${label})`;
                setBanner(msg);
                if (remoteStatusEl) remoteStatusEl.textContent = msg;

                const tPat0 = performance.now();
                if (step.pattern) {
                    await sendPattern(step.pattern);
                }
                const tPat1 = performance.now();
                const waitMs = step.settle_ms != null ? Number(step.settle_ms) : i === 0 ? warmupMs : settleMs;
                await sleep(waitMs);
                await waitForFreshVideoFrame();
                offCtx.drawImage(video, 0, 0, capW, capH);
                const tCap = performance.now();
                const blob = await canvasToBlob(offscreen, format, quality);
                captured.push({ index: i, label, blob });
                timings.push({
                    index: i,
                    label,
                    pattern_ms: Math.round(tPat1 - tPat0),
                    capture_t_ms: Math.round(tCap - tStart),
                    bytes: blob.size,
                });
            }

            if (turnOff) {
                await sendPattern({ kind: "off" }).catch(() => {});
            }

            for (let i = 0; i < captured.length; i++) {
                const item = captured[i];
                const msg = `Remote Lab [${runId}]: upload ${i + 1}/${captured.length}`;
                setBanner(msg);
                if (remoteStatusEl) remoteStatusEl.textContent = msg;
                const fname = `${String(item.index).padStart(3, "0")}_${item.label}`;
                const res = await fetch(
                    `/scan/debug/frame/${encodeURIComponent(runId)}/${encodeURIComponent(fname)}`,
                    {
                        method: "POST",
                        headers: { "Content-Type": format },
                        body: item.blob,
                    }
                );
                if (!res.ok) {
                    throw new Error(`Upload failed for ${fname}: HTTP ${res.status}`);
                }
            }

            const videoTrack = stream.getVideoTracks()[0];
            const cameraSettings = videoTrack && videoTrack.getSettings ? videoTrack.getSettings() : {};
            await fetch(`/scan/debug/finish/${encodeURIComponent(runId)}`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    status: "done",
                    run_id: runId,
                    width: capW,
                    height: capH,
                    video_width: vw,
                    video_height: vh,
                    format,
                    quality,
                    settle_ms: settleMs,
                    warmup_ms: warmupMs,
                    camera_settings: cameraSettings,
                    steps,
                    timings,
                }),
            });

            setBanner(`Remote Lab [${runId}]: done (${captured.length} frames)`);
            if (remoteStatusEl) remoteStatusEl.textContent = `Connected — last run ${runId} (${captured.length} frames)`;
        } catch (err) {
            await sendPattern({ kind: "off" }).catch(() => {});
            await fetch(`/scan/debug/finish/${encodeURIComponent(runId)}`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ status: "error", error: String(err.message || err) }),
            }).catch(() => {});
            setBanner(`Remote Lab error: ${err.message}`);
            if (remoteStatusEl) remoteStatusEl.textContent = `Error: ${err.message}`;
        } finally {
            isScanning = false;
            captureBtn.disabled = !stream;
        }
    }

    async function pollRemoteCommand() {
        if (!remoteToggle || !remoteToggle.checked || isScanning) return;
        try {
            const res = await fetch("/scan/debug/command", { cache: "no-store" });
            if (!res.ok) return;
            const data = await res.json();
            if (data && data.command) {
                await executeRemoteRecipe(data.command);
            }
        } catch (_) {
            // Transient network hiccup; next tick will retry
        }
    }

    function startRemoteLab() {
        stopRemoteLab();
        requestWakeLock();
        if (remoteStatusEl) remoteStatusEl.textContent = "Connected — waiting for trigger...";
        pollRemoteCommand();
        remotePollTimer = setInterval(pollRemoteCommand, 1000);
    }

    function stopRemoteLab() {
        if (remotePollTimer) {
            clearInterval(remotePollTimer);
            remotePollTimer = null;
        }
        releaseWakeLock();
        if (remoteStatusEl && (!remoteToggle || !remoteToggle.checked)) {
            remoteStatusEl.textContent = "Off";
        }
    }

    if (remoteToggle) {
        remoteToggle.addEventListener("change", () => {
            if (remoteToggle.checked) {
                startCamera().then(startRemoteLab);
            } else {
                stopRemoteLab();
                setBanner("");
            }
        });
    }

    document.addEventListener("visibilitychange", () => {
        if (document.visibilityState === "visible" && remoteToggle && remoteToggle.checked) {
            requestWakeLock();
        }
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
            if (remoteToggle) remoteToggle.checked = false;
            stopRemoteLab();
            stopCamera();
        },
    };
};
