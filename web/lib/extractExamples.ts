// Small starting schemas for the Extract panel. Each one passes the backend compiler (docintel/extract/schema.py):
// objects nest at most 3 deep, arrays are not supported, and every object lists its `required` keys.

export interface ExtractExample {
  id: "accounting" | "legal" | "research";
  label: string;
  schema: Record<string, unknown>;
}

const str = (description: string) => ({ type: "string", description });
const maybe = (type: string, description: string, extra: Record<string, unknown> = {}) => ({
  type: [type, "null"],
  description,
  ...extra,
});

export const EXTRACT_EXAMPLES: ExtractExample[] = [
  {
    id: "accounting",
    label: "Accounting: invoice",
    schema: {
      type: "object",
      properties: {
        invoice_number: str("The invoice number as printed"),
        invoice_date: { type: "string", format: "date", description: "Date the invoice was issued" },
        due_date: maybe("string", "Payment due date, if stated", { format: "date" }),
        po_number: maybe("string", "The buyer's purchase order number, if the invoice shows one"),
        currency: { type: "string", enum: ["USD", "EUR", "GBP", "AUD", "other"], description: "Currency of the amounts" },
        seller: {
          type: "object",
          description: "The party issuing the invoice",
          properties: {
            name: str("Legal or trading name"),
            tax_id: maybe("string", "VAT, GST or tax number, if shown"),
            address: maybe("string", "Postal address on one line"),
          },
          required: ["name", "tax_id", "address"],
        },
        buyer: {
          type: "object",
          description: "The party being billed",
          properties: {
            name: str("Legal or trading name"),
            address: maybe("string", "Postal address on one line"),
          },
          required: ["name", "address"],
        },
        subtotal: maybe("number", "Total before tax"),
        tax_total: maybe("number", "Total tax"),
        total: { type: "number", description: "Total amount due" },
      },
      required: [
        "invoice_number", "invoice_date", "due_date", "po_number", "currency", "seller", "buyer", "subtotal",
        "tax_total", "total",
      ],
    },
  },
  {
    id: "legal",
    label: "Legal: contract",
    schema: {
      type: "object",
      properties: {
        title: str("The agreement's title"),
        party_a: str("First party's full legal name"),
        party_b: str("Second party's full legal name"),
        effective_date: { type: "string", format: "date", description: "Date the agreement takes effect" },
        governing_law: str("Jurisdiction whose law governs the agreement"),
        term: {
          type: "object",
          description: "How long the agreement lasts",
          properties: {
            initial_months: maybe("integer", "Length of the initial term in months"),
            auto_renewal: { type: "boolean", description: "Whether the agreement renews automatically" },
            notice_days: maybe("integer", "Days of notice needed to terminate or stop a renewal"),
          },
          required: ["initial_months", "auto_renewal", "notice_days"],
        },
      },
      required: ["title", "party_a", "party_b", "effective_date", "governing_law", "term"],
    },
  },
  {
    id: "research",
    label: "Research: paper",
    schema: {
      type: "object",
      properties: {
        title: str("The paper's title"),
        authors: str("All authors as printed, separated by semicolons"),
        venue: maybe("string", "Journal or conference name, if stated"),
        year: maybe("integer", "Year of publication"),
        paper_type: {
          type: "string",
          enum: ["research article", "review", "case study", "preprint", "other"],
          description: "The kind of paper",
        },
        doi: maybe("string", "The DOI, if printed"),
        abstract: str("The abstract, as written"),
      },
      required: ["title", "authors", "venue", "year", "paper_type", "doi", "abstract"],
    },
  },
];

/** An example's text as the editor shows it. */
export const exampleText = (example: ExtractExample) => JSON.stringify(example.schema, null, 2);
