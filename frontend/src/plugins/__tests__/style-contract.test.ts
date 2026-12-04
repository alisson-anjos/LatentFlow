/**
 * (g) Stylesheet contract: every documented `--lf-plugin-*` variable resolves in every theme and
 * every documented `lf-plugin-*` class exists. Module UIs style themselves with these, so a core
 * CSS refactor that drops one would make modules render unstyled or unreadable.
 *
 * Also guards the legacy safelist: every utility class the shipped `_example_module/web/index.js`
 * uses must still be generated (Tailwind only emits classes it finds in core source or the
 * `@source inline(...)` list), or the example renders unstyled.
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';

const css = readFileSync(path.resolve(process.cwd(), 'src', 'index.css'), 'utf8');
const exampleJs = readFileSync(
  path.resolve(process.cwd(), '..', 'custom_modules', '_example_module', 'web', 'index.js'),
  'utf8',
);

/** Frozen at plugin API 1.0: only ever add. */
const CONTRACT_VARIABLES = ['bg', 'surface', 'border', 'text', 'muted', 'accent', 'danger', 'radius'].map((n) => `--lf-plugin-${n}`);
const CONTRACT_CLASSES = [
  'lf-plugin-card',
  'lf-plugin-btn',
  'lf-plugin-btn-primary',
  'lf-plugin-input',
  'lf-plugin-label',
  'lf-plugin-muted',
  'lf-plugin-code',
];
/** Colour tokens each non-default theme must set itself (inheriting dark colours into light is a bug). */
const THEMED_COLOR_VARIABLES = ['bg', 'surface', 'border', 'text', 'muted', 'danger'].map((n) => `--lf-plugin-${n}`);
const THEMES = ['midnight', 'oled', 'light'] as const;

function stripComments(text: string): string {
  return text.replace(/\/\*[\s\S]*?\*\//g, '');
}

/** Bodies of every top-level rule whose selector is exactly `selector`. */
function ruleBodies(text: string, selector: string): string[] {
  const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const re = new RegExp(`(^|[}\\n])\\s*${escaped}\\s*\\{`, 'g');
  const bodies: string[] = [];
  let m: RegExpExecArray | null;
  while ((m = re.exec(text))) {
    let depth = 1;
    let i = re.lastIndex;
    const start = i;
    while (i < text.length && depth > 0) {
      if (text[i] === '{') depth++;
      else if (text[i] === '}') depth--;
      i++;
    }
    bodies.push(text.slice(start, i - 1));
  }
  return bodies;
}

function declaredVariables(bodies: string[]): Set<string> {
  const out = new Set<string>();
  for (const body of bodies) {
    for (const m of body.matchAll(/(--lf-plugin-[a-z-]+)\s*:/g)) out.add(m[1]);
  }
  return out;
}

const code = stripComments(css);
const baseVars = declaredVariables(ruleBodies(code, ':root'));

describe('plugin stylesheet contract', () => {
  it('documents exactly the contract names in the index.css header', () => {
    const header = css.match(/PLUGIN STYLE CONTRACT[\s\S]*?\*\//);
    expect(header, 'index.css must keep the PLUGIN STYLE CONTRACT comment').not.toBeNull();
    const documentedVars = new Set(header![0].match(/--lf-plugin-[a-z]+(?:-[a-z]+)*/g) ?? []);
    const documentedClasses = new Set(
      (header![0].match(/(?<![-\w])lf-plugin-[a-z]+(?:-[a-z]+)*/g) ?? []).filter((c) => !c.startsWith('lf-plugin-host')),
    );
    expect([...documentedVars].sort()).toEqual([...CONTRACT_VARIABLES].sort());
    expect([...documentedClasses].sort()).toEqual([...CONTRACT_CLASSES].sort());
  });

  it('defines every contract variable for the default (obsidian) theme', () => {
    for (const v of CONTRACT_VARIABLES) expect(baseVars.has(v), `:root must define ${v}`).toBe(true);
  });

  for (const theme of THEMES) {
    it(`resolves every contract variable in the ${theme} theme`, () => {
      const bodies = ruleBodies(code, `:root[data-theme="${theme}"]`);
      expect(bodies.length, `index.css must have a :root[data-theme="${theme}"] block`).toBeGreaterThan(0);
      const themeVars = declaredVariables(bodies);
      for (const v of CONTRACT_VARIABLES) {
        expect(themeVars.has(v) || baseVars.has(v), `${v} must resolve in the ${theme} theme`).toBe(true);
      }
      for (const v of THEMED_COLOR_VARIABLES) {
        expect(themeVars.has(v), `the ${theme} theme must set ${v} itself`).toBe(true);
      }
    });
  }

  it('defines every contract class', () => {
    for (const cls of CONTRACT_CLASSES) {
      const re = new RegExp(`\\.${cls.replace(/-/g, '\\-')}(?![\\w-])[^{}]*\\{`);
      expect(re.test(code), `index.css must define .${cls}`).toBe(true);
    }
  });

  it('keeps contract classes overridable (inside @layer components)', () => {
    const layers = ruleBodies(code, '@layer components').join('\n');
    for (const cls of CONTRACT_CLASSES) {
      const re = new RegExp(`\\.${cls.replace(/-/g, '\\-')}(?![\\w-])[^{}]*\\{`);
      expect(re.test(layers), `.${cls} must live in @layer components`).toBe(true);
    }
  });

  it('still generates every class used by the shipped _example_module UI', () => {
    const safelist = new Set(
      [...code.matchAll(/@source\s+inline\(\s*"([^"]*)"\s*\)/g)].flatMap((m) => m[1].split(/\s+/).filter(Boolean)),
    );
    const used = [...exampleJs.matchAll(/className:\s*(['"`])([^'"`]*)\1/g)].flatMap((m) => m[2].split(/\s+/).filter(Boolean));
    expect(used.length).toBeGreaterThan(0);
    const missing = used.filter((c) => !c.startsWith('lf-plugin-') && !safelist.has(c));
    expect(missing, 'add these to the @source inline(...) legacy safelist or switch the example to lf-plugin-* classes').toEqual([]);
    for (const c of used.filter((x) => x.startsWith('lf-plugin-'))) {
      expect(CONTRACT_CLASSES, `${c} is not a contract class`).toContain(c);
    }
  });
});
