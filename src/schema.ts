/** Recursively reads data without changing its flat, dotted key names. */
export function shape<T>(value: T): T {
  if (Array.isArray(value)) return value.map(shape) as T;
  if (value === null || typeof value !== "object") return value;
  return Object.fromEntries(Object.entries(value).map(([name, item]) => [name, shape(item)])) as T;
}

/** Recursively serializes runtime data while preserving dotted key names. */
export function dot<T>(value: T): T {
  if (Array.isArray(value)) return value.map(dot) as T;
  if (value === null || typeof value !== "object") return value;
  return Object.fromEntries(Object.entries(value).map(([name, item]) => [name, dot(item)])) as T;
}
