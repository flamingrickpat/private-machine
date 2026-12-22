import DOMPurify from "dompurify";
import { Marked, Renderer, type Tokens } from "marked";

// Model replies can quote arbitrary prompt and chat text. Keep raw markup visible
// and leave navigation to the debugger's separately validated evidence links.
class AnswerRenderer extends Renderer {
  override html(token: Tokens.HTML | Tokens.Tag): string {
    const literal = document.createElement("span");
    literal.textContent = token.text;
    return literal.innerHTML;
  }

  override link(token: Tokens.Link): string {
    return this.parser.parseInline(token.tokens);
  }

  override image(token: Tokens.Image): string {
    return this.parser.parseInline(token.tokens);
  }

  override checkbox(token: Tokens.Checkbox): string {
    return token.checked ? "☑ " : "☐ ";
  }
}

const markdown = new Marked({ gfm: true, breaks: true });

export function renderAnswer(answer: string): HTMLDivElement {
  const body = document.createElement("div");
  body.className = "ask-markdown";
  const html = markdown.parse(answer, { async: false, renderer: new AnswerRenderer() });
  const formatted = DOMPurify.sanitize(html, {
    RETURN_DOM_FRAGMENT: true,
    ALLOWED_TAGS: [
      "p",
      "strong",
      "em",
      "del",
      "br",
      "hr",
      "blockquote",
      "pre",
      "code",
      "h1",
      "h2",
      "h3",
      "h4",
      "h5",
      "h6",
      "ol",
      "ul",
      "li",
      "table",
      "thead",
      "tbody",
      "tr",
      "th",
      "td",
    ],
    ALLOWED_ATTR: ["start"],
    ALLOW_DATA_ATTR: false,
    ALLOW_ARIA_ATTR: false,
  });
  if (!formatted) throw new Error("Unable to sanitize the debugger answer.");
  body.append(formatted);
  return body;
}
