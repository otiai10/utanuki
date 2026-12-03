import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { ja } from "./ja";
import { en } from "./en";

/** Every language has every key of the Japanese dictionary, with the same argument types. */
export type Dictionary = { [K in keyof typeof ja]: (typeof ja)[K] };
export type Lang = "ja" | "en";
const dictionaries: Record<Lang, Dictionary> = { ja, en };

const KEY = "utanuki.lang";

function initial(): Lang {
  try {
    const saved = localStorage.getItem(KEY);
    if (saved === "ja" || saved === "en") return saved;
  } catch {
    // Storage can be unavailable; fall back to the system language.
  }
  return navigator.language.toLowerCase().startsWith("ja") ? "ja" : "en";
}

const Context = createContext<{ t: Dictionary; lang: Lang; setLang: (l: Lang) => void }>({
  t: ja,
  lang: "ja",
  setLang: () => {},
});

export function I18nProvider({ children }: { children: ReactNode }) {
  const [lang, setLangState] = useState<Lang>(initial);
  useEffect(() => {
    document.documentElement.lang = lang;
  }, [lang]);
  const setLang = (l: Lang) => {
    setLangState(l);
    try {
      localStorage.setItem(KEY, l);
    } catch {
      // Not remembered across restarts; still switches now.
    }
  };
  return <Context.Provider value={{ t: dictionaries[lang], lang, setLang }}>{children}</Context.Provider>;
}

export const useI18n = () => useContext(Context);
