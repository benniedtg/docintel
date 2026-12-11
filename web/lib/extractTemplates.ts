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

/** Leaf fields of a schema: properties that are not objects, counted through nested objects. */
export function leafCount(schema: unknown): number {
  const props = (schema as Json | null)?.properties;
  if (props === null || typeof props !== "object" || Array.isArray(props)) return 0;
  let n = 0;
  for (const child of Object.values(props as Json)) {
    const c = child as Json | null;
    n += c && c.type === "object" && c.properties ? leafCount(c) : 1;
  }
  return n;
}
