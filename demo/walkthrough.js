(() => {
    "use strict";

    const navigation = document.getElementById("demo-steps");
    const stages = [...document.querySelectorAll("[data-stage]")];
    const links = [...navigation.querySelectorAll("a")];

    function showStage(moveFocus) {
        const hash = window.location.hash.slice(1);
        const target = document.getElementById(hash);
        const stage = target?.closest("[data-stage]");
        if (moveFocus && hash && hash !== "top" && !stage) return;

        const activeStage = stage ?? stages[0];
        for (const panel of stages) panel.hidden = panel !== activeStage;
        for (const link of links) {
            if (link.hash === `#${activeStage.id}`) {
                link.setAttribute("aria-current", "step");
            } else {
                link.removeAttribute("aria-current");
            }
        }

        const disclosure = target instanceof HTMLDetailsElement ? target : null;
        if (disclosure) disclosure.open = true;
        if (!moveFocus && !stage) return;

        const heading = hash === "top"
            ? document.getElementById("hero-title")
            : activeStage.querySelector("h2");
        const focusTarget = disclosure?.querySelector("summary") ?? heading;
        const scrollTarget = disclosure ?? navigation;
        if (focusTarget === heading) heading.tabIndex = -1;
        if (moveFocus) focusTarget.focus({ preventScroll: true });
        if (hash === "top") {
            window.scrollTo({ top: 0, behavior: "instant" });
        } else {
            scrollTarget.scrollIntoView({ block: "start", behavior: "instant" });
        }
    }

    window.addEventListener("hashchange", () => showStage(true));
    showStage(false);
})();
