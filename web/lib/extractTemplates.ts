import templates from "./extract-templates.json";

export interface ExtractTemplate {
  id: string;
  category: string;
  name: string;
  description: string;
  schema: Record<string, unknown>;
}

export const EXTRACT_TEMPLATES: ExtractTemplate[] = templates as ExtractTemplate[];

export const TEMPLATE_CATEGORIES = ["Finance & Accounting", "Legal", "Insurance", "Healthcare"];

// A one-field skeleton. The empty property name is deliberate: the server reports it until the user names the field.
export const MANUAL_SCHEMA_TEXT = `{
  "additionalProperties": false,
  "properties": {
    "": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ]
    }
  },
  "required": [
    ""
  ],
  "type": "object"
}`;

type Json = Record<string, unknown>;

/** The schema of a list's items, following a `$ref` into `$defs`. */
function itemOf(list: Json, root: unknown): Json | null {
  const item = list.items as Json | null | undefined;
  const ref = typeof item?.$ref === "string" && item.$ref.startsWith("#/$defs/") ? item.$ref.slice(8) : null;
  const defs = (root as Json | null)?.$defs as Json | undefined;
  return ref !== null ? ((defs?.[ref] as Json | undefined) ?? null) : (item ?? null);
}

/** Leaf fields of a schema: properties that are not objects, counted through nested objects. A list counts its item's leaves once. */
export function leafCount(schema: unknown, root: unknown = schema): number {
  const props = (schema as Json | null)?.properties;
  if (props === null || typeof props !== "object" || Array.isArray(props)) return 0;
  let n = 0;
  for (const child of Object.values(props as Json)) {
    const c = child as Json | null;
    const item = c && c.type === "array" ? itemOf(c, root) : c;
    n += item && item.type === "object" && item.properties ? leafCount(item, root) : 1;
  }
  return n;
}
