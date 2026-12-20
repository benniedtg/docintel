import { Fragment, type ReactNode } from "react";
import { Formula, MathText } from "./Formula";

const HEADING = /^\*\*(.+)\*\*$/;
const POINT = /^- ([\s\S]*?)(?: \[(\d+)\])?$/;
const DISPLAY = /\$\$([\s\S]+?)\$\$/;

/** An answer. A short one is a sentence or two, with the marks of its citations after it. A detailed one is what
 * answer.py writes: an overview, then points ("- text [n]") under headings ("**heading**"), each with its own mark.
 * `mark` draws the mark of a citation (from 0); `count` is how many there are. */
export function AnswerText({ content, count, mark }: { content: string; count: number; mark: (i: number) => ReactNode }) {
  const lines = content.split("\n");
  const detailed = lines.some((line) => Number(POINT.exec(line)?.[2] ?? 0) > 0);
  if (!detailed) {
    return (
      <p className="whitespace-pre-line leading-relaxed text-ink">
        <MathText text={content} />
        {Array.from({ length: count }, (_, i) => <Fragment key={i}>{mark(i)}</Fragment>)}
      </p>
    );
  }
  const parts: ReactNode[] = [];
  let points: ReactNode[] = [];
  const flush = () => {
    if (points.length) parts.push(<ul key={`u${parts.length}`} className="list-disc space-y-1.5 pl-5 marker:text-ink-muted">{points}</ul>);
    points = [];
  };
  lines.forEach((line, at) => {
    const point = POINT.exec(line);
    if (point) {
      const n = Number(point[2] ?? 0);
      points.push(<li key={at}><Text text={point[1]} />{n >= 1 && n <= count && mark(n - 1)}</li>);
      return;
    }
    flush();
    const heading = HEADING.exec(line);
    if (heading) parts.push(<h4 key={at} className="pt-1 font-semibold"><Text text={heading[1]} /></h4>);
    else if (line.trim()) parts.push(<p key={at}><Text text={line} /></p>);
  });
  flush();
  return <div className="space-y-2 break-words leading-relaxed text-ink">{parts}</div>;
}

function Text({ text }: { text: string }) {
  return text.split(/(\$\$[\s\S]+?\$\$)/).map((piece, i) => {
    const display = DISPLAY.exec(piece);
    return display ? <Formula key={i} latex={display[1]} /> : <MathText key={i} text={piece} />;
  });
}
