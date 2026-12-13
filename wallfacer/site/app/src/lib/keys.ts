import { keys } from "@/lib/data";

/** The formatted string of a writeup key. Throws on an unknown key, so a renamed key fails the build. */
export function keyValue(k: string): string {
  const v = Object.prototype.hasOwnProperty.call(keys, k) ? keys[k] : undefined;
  if (v === undefined) throw new Error(`K: unknown key ${JSON.stringify(k)}`);
  return v;
}
