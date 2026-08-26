const FALLBACK_LOCALE = "en-US";

/** Return an ECMA-402 locale, tolerating glibc-only tags such as en-US@posix. */
export function browserSafeLocale(language: string): string {
  try {
    new Intl.NumberFormat(language);
    return language;
  } catch (error: unknown) {
    if (!(error instanceof RangeError)) throw error;
    return FALLBACK_LOCALE;
  }
}

/** Normalize Navigator.language before locale-sensitive dependencies evaluate. */
export function installBrowserSafeLocale(target: Navigator = navigator): string {
  const safe = browserSafeLocale(target.language);
  if (safe !== target.language) {
    Object.defineProperty(target, "language", {
      configurable: true,
      get: () => safe,
    });
  }
  return safe;
}
