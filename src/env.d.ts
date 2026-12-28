import type { AutoSubApi } from '../electron/preload';

declare global {
  interface Window {
    autosub: AutoSubApi;
  }
}

export {};
