import { installBrowserSafeLocale } from "./locale";

// uPlot constructs an Intl formatter while its module evaluates. Chromium can
// inherit glibc locale suffixes that ECMA-402 rejects, so normalize first and
// load the application only after the browser environment is safe.
installBrowserSafeLocale();
void import("./app");
