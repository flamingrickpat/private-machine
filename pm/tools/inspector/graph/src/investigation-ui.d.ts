export function api<T>(path: string, args: Record<string, string | number>, signal: AbortSignal): Promise<T>;
export function route(section: string, params: Record<string, string | number | null>): string;
