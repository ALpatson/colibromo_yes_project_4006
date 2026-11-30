import { StyleSheet, View } from "react-native";

import { type Label, TOP_DOWN } from "@/api";
import type { Palette } from "@/constants/theme";

/** Three short marks, up to bottom: oak for a height that is filmed. */
export function MiniHeights({ filmed, theme }: { filmed: Label[]; theme: Palette }) {
  return (
    <View style={styles.marks} accessibilityLabel={`${filmed.length} of 3 heights filmed`}>
      {TOP_DOWN.map((label) => (
        <View
          key={label}
          style={[
            styles.mark,
            { backgroundColor: filmed.includes(label) ? theme.doneMark : theme.border },
          ]}
        />
      ))}
    </View>
  );
}

const styles = StyleSheet.create({
  marks: { width: 22, gap: 4 },
  mark: { height: 5, borderRadius: 3 },
});
