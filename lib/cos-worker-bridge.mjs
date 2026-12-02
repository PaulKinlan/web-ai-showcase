// Side-effect entry point for standalone model workers: activates the WICG Cross-Origin Storage
// CacheStorage bridge when navigator.crossOriginStorage is available (no-op otherwise).
import { installCrossOriginCacheBridge } from "./cross-origin-storage.mjs";

installCrossOriginCacheBridge();
