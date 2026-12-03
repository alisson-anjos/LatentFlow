import type { ValidationIssue } from '../types/graph';

/** The issue in the interface language; the server's English message when there is no translation. */
export function issueText(issue: ValidationIssue, t: (key: string) => string): string {
  if (!issue.code) return issue.message;
  const key = `issue.${issue.code}`;
  const template = t(key);
  if (template === key) return issue.message;
  return template.replace(/\{(\w+)\}/g, (whole, name: string) => issue.args?.[name] ?? whole);
}
