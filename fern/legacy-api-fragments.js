(() => {
    // Sphinx used dotted Python names. Fern uses dashes between the same name parts.
    const docsPath = /^\/nemo\/rl\/(?:nightly\/)?(.+?)\/?$/;
    const apiModulePath = /^nemo-rl\/nemo_rl\/([a-zA-Z_]\w*(?:\/[a-zA-Z_]\w*)*)$/;
    // fern/versions/nightly.yml owns these routes (API tab slug + page slug), and the
    // old-API redirects in fern/docs.yml repeat them. When a slug changes there, update
    // this map and the redirects; tests/unit/test_fern_legacy_api_routes.py checks all three.
    const packagePages = new Map([
        ["api-reference/nemo-rl", "nemo_rl"],
        ["api-reference/nemo-rl-package-info", "nemo_rl.package_info"],
        ["api-reference/nemo-rl-transformers-compat", "nemo_rl.transformers_compat"],
    ]);
    const dottedSymbol = /^nemo_rl(?:\.[a-zA-Z_]\w*)+$/;
    let stopWaiting;

    function followLegacyFragment() {
        stopWaiting?.();
        const { href, pathname, hash } = window.location;
        const page = pathname.match(docsPath)?.[1];
        if (!page || !hash) return;
        const module = page.match(apiModulePath)?.[1];
        const moduleName = module ? "nemo_rl." + module.replaceAll("/", ".") : packagePages.get(page);
        if (!moduleName) return;

        let symbol;
        try {
            symbol = decodeURIComponent(hash.slice(1));
        } catch {
            return;
        }
        if (!dottedSymbol.test(symbol) || !symbol.startsWith(moduleName + ".")) return;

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
