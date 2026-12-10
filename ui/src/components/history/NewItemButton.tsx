import { Plus } from "lucide-react";

import { Button } from "@/components/ui/button";
import { newItemShortcutTitle } from "@/hooks/useNewItemShortcut";
import { isMacPlatform } from "@/lib/platform";

/**
 * A page's "New …" action, which Cmd/Ctrl+N also runs. It is the primary
 * button on a list page; a record page shows it as `outline`, since the
 * record's own action (Export, Download) is the primary one there.
 */
export function NewItemButton({
  label,
  onClick,
  variant = "default",
}: {
  label: string;
  onClick: () => void;
  variant?: "default" | "outline";
}) {
  return (
    <Button
      type="button"
      variant={variant}
      size="sm"
      className="h-9 gap-2"
      onClick={onClick}
      title={newItemShortcutTitle(label)}
      aria-keyshortcuts={isMacPlatform() ? "Meta+N" : "Control+N"}
    >
      <Plus className="h-4 w-4" />
      {label}
      <kbd aria-hidden="true" className="font-sans text-[11px] opacity-70">
        {isMacPlatform() ? "⌘N" : "Ctrl N"}
      </kbd>
    </Button>
  );
}
