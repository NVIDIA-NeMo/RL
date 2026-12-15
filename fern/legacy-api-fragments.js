(() => {
    // Sphinx used dotted Python names. Fern uses dashes between the same name parts.
    const apiModulePath = /^\/nemo\/rl\/(?:nightly\/)?nemo-rl\/nemo_rl\/([a-zA-Z_]\w*(?:\/[a-zA-Z_]\w*)*)\/?$/;
    const dottedSymbol = /^nemo_rl(?:\.[a-zA-Z_]\w*){2,}$/;
    let stopWaiting;

    function followLegacyFragment() {
        stopWaiting?.();
        const { href, pathname, hash } = window.location;
        const module = pathname.match(apiModulePath);
        if (!module || !hash) return;

        let symbol;
        try {
            symbol = decodeURIComponent(hash.slice(1));
        } catch {
            return;
        }
        const modulePrefix = "nemo_rl." + module[1].replaceAll("/", ".") + ".";
        if (!dottedSymbol.test(symbol) || !symbol.startsWith(modulePrefix)) return;

        function scrollToSymbol() {
            if (window.location.href !== href || document.getElementById(symbol)) return true;
            const target = document.getElementById(symbol.replaceAll(".", "-"));
            if (!target) return false;
            target.scrollIntoView();
            return true;
        }

        if (scrollToSymbol()) return;

        // A client-side transition can change the URL before Fern renders the destination.
        const observer = new MutationObserver(() => {
            if (scrollToSymbol()) stopWaiting();
        });
        const timeout = window.setTimeout(() => stopWaiting(), 5000);
        stopWaiting = () => {
            observer.disconnect();
            window.clearTimeout(timeout);
            stopWaiting = undefined;
        };
        observer.observe(document.body, { childList: true, subtree: true });
    }

    window.addEventListener("hashchange", followLegacyFragment);
    window.addEventListener("popstate", followLegacyFragment);
    followLegacyFragment();
})();
