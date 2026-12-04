/**
 * (f) Slot mount points: a cheap static guard against a core UI refactor silently dropping a plugin
 * slot. It reads the Studio components that host the slots and checks that each still imports the
 * slot from plugins/PluginHost and renders it. If you move a slot on purpose, update the expected
 * file here in the same change (modules depend on every slot being mounted somewhere).
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';

// Vitest runs from frontend/ (import.meta.url is not a file: URL under jsdom).
const SRC = path.resolve(process.cwd(), 'src');

function source(rel: string): string {
  return readFileSync(path.resolve(SRC, rel), 'utf8');
}

/** Source without comments, so a commented-out slot does not count as mounted. */
function code(rel: string): string {
  return source(rel)
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/(^|[^:'"`])\/\/.*$/gm, '$1');
}

function importsFromPluginHost(text: string, name: string, fromPath: string): boolean {
  const re = new RegExp(`import\\s*\\{[^}]*\\b${name}\\b[^}]*\\}\\s*from\\s*['"]${fromPath.replace(/[.*+?^${}()|[\]\\/]/g, '\\$&')}['"]`);
  return re.test(text);
}

function rendersJsx(text: string, name: string): boolean {
  return new RegExp(`<${name}(\\s|/|>)`).test(text);
}

const MOUNTS: Array<{ file: string; importPath: string; components: string[] }> = [
  { file: 'App.tsx', importPath: './plugins/PluginHost', components: ['PluginHostProvider', 'PluginModalHost'] },
  { file: 'components/TopBar.tsx', importPath: '../plugins/PluginHost', components: ['PluginTopBarSlot'] },
  { file: 'components/NodeInspector.tsx', importPath: '../plugins/PluginHost', components: ['PluginInspectorSlot'] },
  { file: 'components/SettingsModal.tsx', importPath: '../plugins/PluginHost', components: ['PluginSettingsPanel'] },
];

describe('plugin slot mount points', () => {
  for (const mount of MOUNTS) {
    for (const component of mount.components) {
      it(`${mount.file} imports and renders <${component}>`, () => {
        const text = code(mount.file);
        expect(importsFromPluginHost(text, component, mount.importPath), `${mount.file} must import ${component} from ${mount.importPath}`).toBe(
          true,
        );
        expect(rendersJsx(text, component), `${mount.file} must render <${component}>`).toBe(true);
      });
    }
  }

  it('App.tsx wraps the Studio in PluginHostProvider with an enabled flag', () => {
    const text = code('App.tsx');
    expect(text).toMatch(/<PluginHostProvider\s+enabled=\{/);
    expect(text).toMatch(/<\/PluginHostProvider>/);
    // the modal host must sit inside the provider
    const open = text.indexOf('<PluginHostProvider');
    const modal = text.indexOf('<PluginModalHost');
    const close = text.lastIndexOf('</PluginHostProvider>');
    expect(open).toBeGreaterThanOrEqual(0);
    expect(modal).toBeGreaterThan(open);
    expect(close).toBeGreaterThan(modal);
  });

  it('App.tsx still renders TopBar and SettingsModal (the hosts of the top bar and settings slots)', () => {
    const text = code('App.tsx');
    expect(text).toMatch(/<TopBar(\s|\/|>)/);
    expect(text).toMatch(/<SettingsModal(\s|\/|>)/);
  });

  it('NodeInspector.tsx passes the full inspector context to the slot', () => {
    const text = code('components/NodeInspector.tsx');
    const match = text.match(/<PluginInspectorSlot\b([\s\S]*?)\/>/);
    expect(match, 'NodeInspector.tsx must render <PluginInspectorSlot ... />').not.toBeNull();
    for (const prop of ['nodeType', 'nodeId', 'params', 'onParamChange']) {
      expect(match![1], `PluginInspectorSlot must receive ${prop}`).toMatch(new RegExp(`\\b${prop}=`));
    }
  });

  it('SettingsModal.tsx keeps a plugins tab that renders the settings panel', () => {
    const text = code('components/SettingsModal.tsx');
    expect(text).toMatch(/['"]plugins['"]/);
    expect(text).toMatch(/tab\s*===\s*['"]plugins['"][\s\S]{0,80}<PluginSettingsPanel/);
  });
});
