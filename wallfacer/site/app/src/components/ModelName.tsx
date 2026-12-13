import { Badge } from "@/components/Badge";
import { modelName } from "@/lib/models";

/** A board model's display name (models.ts), with the SUBSET badge when it ran the fixed subset only. */
export function ModelName({ id, subsetOnly = false }: { id: string; subsetOnly?: boolean }) {
  return (
    <span className="model-name" data-model={id} title={id}>
      {modelName(id)}
      {subsetOnly ? (
        <>
          {" "}
          <Badge kind="subset" />
        </>
      ) : null}
    </span>
  );
}
