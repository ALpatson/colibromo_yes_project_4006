/**
 * Which server the app talks to (PRD R6.3): the laptop's address and pairing
 * code, both printed by `cpipe ui --phone`. Kept on the phone between launches.
 */
import AsyncStorage from "@react-native-async-storage/async-storage";
import { useCallback, useEffect, useState } from "react";

export type Server = { address: string; code: string };

const KEY = "server";

export async function loadServer(): Promise<Server | null> {
  const raw = await AsyncStorage.getItem(KEY);
  if (!raw) return null;
  try {
    const server = JSON.parse(raw) as Server;
    return server.address && server.code ? server : null;
  } catch {
    return null;
  }
}

export const saveServer = (server: Server) => AsyncStorage.setItem(KEY, JSON.stringify(server));

/** The saved server; `undefined` while it is being read. Re-read with `reload`. */
export function useServer() {
  const [server, setServer] = useState<Server | null | undefined>(undefined);
  const reload = useCallback(() => {
    loadServer().then(setServer);
  }, []);
  useEffect(reload, [reload]);
  return { server, reload };
}
