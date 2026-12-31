(() => {
    const POLL_INTERVAL_MS = 3000;

    const statusPill = document.getElementById("status-pill");
    const statusText = document.getElementById("status-text");
    const brightnessSlider = document.getElementById("brightness-slider");
    const brightnessValue = document.getElementById("brightness-value");
    const effectCards = Array.from(document.querySelectorAll(".effect-card"));
    const offBtn = document.getElementById("off-btn");
    const applyBtn = document.getElementById("apply-btn");
    const toast = document.getElementById("toast");

    let selectedEffects = new Set();
    let activeEffects = new Set();
    let currentEffect = null;
    let isDraggingBrightness = false;
    let hasPendingChanges = false;
    let isBusy = false;
    let toastTimer = null;

    function setsEqual(a, b) {
        if (a.size !== b.size) return false;
        for (const item of a) {
            if (!b.has(item)) return false;
        }
        return true;
    }

    function showToast(message, isError = false) {
        toast.textContent = message;
        toast.classList.toggle("is-error", isError);
        toast.hidden = false;

        if (toastTimer) clearTimeout(toastTimer);
        toastTimer = setTimeout(() => {
            toast.hidden = true;
        }, 3000);
    }

    function render() {
        for (const card of effectCards) {
            const name = card.dataset.effect;
            const isSelected = selectedEffects.has(name);
            const isPlaying = currentEffect === name;

            card.classList.toggle("is-selected", isSelected);
            card.classList.toggle("is-playing", isPlaying);
            card.setAttribute("aria-pressed", String(isSelected));

            const badge = card.querySelector(".playing-badge");
            if (badge) badge.hidden = !isPlaying;
        }

        const count = selectedEffects.size;
        if (count === 0) {
            applyBtn.textContent = "Apply (Off)";
        } else if (count === 1) {
            applyBtn.textContent = "Play (1)";
        } else {
            applyBtn.textContent = `Cycle (${count})`;
        }

        hasPendingChanges = !setsEqual(selectedEffects, activeEffects);
        applyBtn.classList.toggle("has-changes", hasPendingChanges);
        applyBtn.disabled = isBusy;
        offBtn.disabled = isBusy;
    }

    function renderStatus(data) {
        activeEffects = new Set(data.selected_effects || []);
        currentEffect = data.current_effect || null;

        if (!hasPendingChanges) {
            selectedEffects = new Set(activeEffects);
        }

        if (!isDraggingBrightness && typeof data.brightness === "number") {
            const pct = Math.max(5, Math.min(100, Math.round(data.brightness * 100)));
            brightnessSlider.value = String(pct);
            brightnessValue.textContent = `${pct}%`;
        }

        statusPill.classList.remove("is-error");
        if (data.ready === false) {
            statusPill.classList.remove("is-active");
            statusText.textContent = "No coordinates.csv";
        } else if (activeEffects.size === 0) {
            statusPill.classList.remove("is-active");
            statusText.textContent = "Off";
        } else if (activeEffects.size === 1) {
            statusPill.classList.add("is-active");
            const only = currentEffect || Array.from(activeEffects)[0];
            statusText.textContent = `Playing: ${only}`;
        } else {
            statusPill.classList.add("is-active");
            statusText.textContent = currentEffect
                ? `Cycling ${activeEffects.size} · ${currentEffect}`
                : `Cycling ${activeEffects.size} effects`;
        }

        render();
    }

    async function fetchStatus(silent = false) {
        try {
            const res = await fetch("/status", { cache: "no-store" });
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const data = await res.json();
            renderStatus(data);
        } catch (err) {
            statusPill.classList.remove("is-active");
            statusPill.classList.add("is-error");
            statusText.textContent = "Offline";
            if (!silent) showToast("Could not reach the tree server.", true);
        }
    }

    async function sendEffects(effectList) {
        isBusy = true;
        render();

        try {
            const res = await fetch("/process", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ selected_effects: effectList }),
            });
            const data = await res.json().catch(() => ({}));
            if (!res.ok) {
                throw new Error(data.error || `HTTP ${res.status}`);
            }

            hasPendingChanges = false;
            selectedEffects = new Set(effectList);
            renderStatus({ ...data, ready: true });

            // Poll once shortly after so current_effect reflects the newly forked process
            if (effectList.length > 0) {
                setTimeout(() => fetchStatus(true), 300);
            }
        } catch (err) {
            showToast(`Failed to update effects: ${err.message}`, true);
        } finally {
            isBusy = false;
            render();
        }
    }

    async function sendBrightness(pct) {
        try {
            const res = await fetch("/brightness", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ brightness: pct / 100 }),
            });
            const data = await res.json().catch(() => ({}));
            if (!res.ok) {
                throw new Error(data.error || `HTTP ${res.status}`);
            }
        } catch (err) {
            showToast(`Failed to set brightness: ${err.message}`, true);
            fetchStatus(true);
        }
    }

    for (const card of effectCards) {
        card.addEventListener("click", () => {
            const name = card.dataset.effect;
            if (selectedEffects.has(name)) {
                selectedEffects.delete(name);
            } else {
                selectedEffects.add(name);
            }
            render();
        });
    }

    applyBtn.addEventListener("click", () => {
        sendEffects(Array.from(selectedEffects));
    });

    offBtn.addEventListener("click", () => {
        selectedEffects.clear();
        sendEffects([]);
    });

    brightnessSlider.addEventListener("input", () => {
        isDraggingBrightness = true;
        brightnessValue.textContent = `${brightnessSlider.value}%`;
    });

    brightnessSlider.addEventListener("change", () => {
        isDraggingBrightness = false;
        sendBrightness(Number(brightnessSlider.value));
    });

    // Initial load + periodic sync while tab is visible
    fetchStatus(false);
    setInterval(() => {
        if (document.visibilityState === "visible" && !isBusy) {
            fetchStatus(true);
        }
    }, POLL_INTERVAL_MS);

    document.addEventListener("visibilitychange", () => {
        if (document.visibilityState === "visible" && !isBusy) {
            fetchStatus(true);
        }
    });
})();
