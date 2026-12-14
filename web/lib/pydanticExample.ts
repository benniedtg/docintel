// A Pydantic model equivalent to a normalized extraction schema, as text for the Extract panel. Documentation only:
// nothing here is executed or accepted back.

type Json = Record<string, unknown>;
type EnumMember = string | number | boolean;

const KEYWORDS = new Set(
  "False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield".split(
    " ",
  ),
);

const pascal = (key: string) => {
  const name = key
    .split(/[^A-Za-z0-9]+/)
    .filter(Boolean)
    .map((w) => w[0].toUpperCase() + w.slice(1))
    .join("");
  return /^[0-9]/.test(name) || name === "" ? `Field${name}` : name;
};

/** The attribute name for a key, the key itself when it is a usable Python name. */
function attribute(key: string) {
  let name = key.replace(/[^A-Za-z0-9_]/g, "_");
  if (/^[0-9]/.test(name) || name.startsWith("_") || name === "") name = `f${name.startsWith("_") ? "" : "_"}${name}`;
  if (KEYWORDS.has(name) || name === "model_config" || name.startsWith("model_")) name = `${name}_`;
  return name;
}

const literal = (m: EnumMember) => (typeof m === "boolean" ? (m ? "True" : "False") : JSON.stringify(m));

/** The model for a normalized schema (the `normalized_schema` of the validate-schema response). */
export function pydanticExample(normalized: Json): string {
  const classes: string[] = [];
  const used = new Set<string>();
  const uses = { date: false, literal: false, optional: false, field: false };

  const className = (key: string, parent: string) => {
    let name = pascal(key);
    if (used.has(name)) name = `${parent}${name}`;
    for (let n = 2; used.has(name); n++) name = `${pascal(key)}${n}`;
    used.add(name);
    return name;
  };

  /** The `$defs` schema a `$ref` names, else the schema itself. */
  const resolve = (node: Json): Json => {
    const ref = typeof node.$ref === "string" && node.$ref.startsWith("#/$defs/") ? node.$ref.slice(8) : null;
    return ref !== null ? ((((normalized.$defs as Json | undefined) ?? {})[ref] as Json | undefined) ?? {}) : node;
  };
  const itemOf = (list: Json): Json => resolve((list.items as Json | undefined) ?? {});
  const itemBase = (node: Json) => (Array.isArray(node.type) ? (node.type.find((t) => t !== "null") as string) : (node.type as string));

  /** The Python type of one schema node, other than a list: an object becomes a class of its own. */
  function typeOf(node: Json, base: string, key: string, parent: string): string {
    if (base === "object") return buildClass(node, className(key, parent));
    if (Array.isArray(node.enum)) {
      const members = (node.enum as (EnumMember | null)[]).filter((m): m is EnumMember => m !== null);
      uses.literal = true;
      return `Literal[${members.map(literal).join(", ")}]`;
    }
    if (node.format === "date") {
      uses.date = true;
      return "date";
    }
    return { string: "str", number: "float", integer: "int", boolean: "bool" }[base] ?? "str";
  }

  /** Writes the class for an object schema, after those of the objects inside it, and returns its name. */
  function buildClass(node: Json, name: string): string {
    const required = new Set((node.required as string[] | undefined) ?? []);
    const lines = [`class ${name}(BaseModel):`];
    const description = node.description;
    if (typeof description === "string") lines.push(`    """${description.replace(/\\/g, "\\\\").replace(/"""/g, '\\"\\"\\"').replace(/\n/g, " ")}"""`, "");
    for (const [key, raw] of Object.entries((node.properties as Record<string, Json>) ?? {})) {
      const child = raw as Json;
      const nullable = Array.isArray(child.type) && child.type.includes("null");
      const base = Array.isArray(child.type) ? (child.type.find((t) => t !== "null") as string) : (child.type as string);
      const item = base === "array" ? itemOf(child) : null;
      let type = item ? `list[${typeOf(item, itemBase(item), key, name)}]` : typeOf(child, base, key, name);
      const isRequired = required.has(key);
      if (nullable || !isRequired) {
        uses.optional = true;
        type = `Optional[${type}]`;
      }
      const attr = attribute(key);
      const args: string[] = [];
      if (!isRequired) args.push("default=None");
      if (attr !== key) args.push(`alias=${JSON.stringify(key)}`);
      if (typeof child.description === "string") args.push(`description=${JSON.stringify(child.description)}`);
      let line = `    ${attr}: ${type}`;
      if (args.length) {
        uses.field = true;
        line += ` = Field(${args.join(", ")})`;
      }
      lines.push(line);
    }
    if (lines[lines.length - 1].startsWith("class") || lines[lines.length - 1] === "") lines.push("    pass");
    classes.push(lines.join("\n"));
    return name;
  }

  buildClass(normalized, className("Extraction", ""));

  const typing = [uses.literal && "Literal", uses.optional && "Optional"].filter(Boolean).join(", ");
  const imports = [
    uses.date && "from datetime import date",
    typing && `from typing import ${typing}`,
    `from pydantic import BaseModel${uses.field ? ", Field" : ""}`,
  ].filter(Boolean);
  return `${imports.join("\n")}\n\n\n${classes.join("\n\n\n")}\n`;
}
