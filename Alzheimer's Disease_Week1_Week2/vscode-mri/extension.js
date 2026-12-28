'use strict';
const vscode = require('vscode');
const { readFileSync } = require('node:fs');
const { readdir } = require('node:fs/promises');
const { basename, dirname, join } = require('node:path');
const { randomBytes } = require('node:crypto');
const { readVolume } = require('./volume');

async function openWeek3(current) {
  // The outputs folder is gitignored and may be missing from workspace search.
  const folders = new Set();
  if (current && /\.nii(\.gz)?$/i.test(current)) folders.add(dirname(current));
  const runners = await vscode.workspace.findFiles('**/run_week3.py');
  for (const runner of runners) {
    if (runner.scheme !== 'file') continue;
    const root = join(dirname(runner.fsPath), 'outputs', 'week3', 'processed_mri');
    for (const source of ['week2', 'part2']) folders.add(join(root, source));
  }
  const scans = [];
  for (const folder of folders) {
    try {
      const entries = await readdir(folder, { withFileTypes: true });
      for (const entry of entries) {
        if (!entry.isFile() || !/\.nii(\.gz)?$/i.test(entry.name)) continue;
        scans.push({
          label: entry.name,
          description: basename(folder),
          uri: vscode.Uri.file(join(folder, entry.name)),
        });
      }
    } catch (error) {
      if (error.code !== 'ENOENT') throw error;
    }
  }
  if (!scans.length) {
    return vscode.window.showInformationMessage(
      'No scans found under outputs/week3/processed_mri. Open the project folder first.',
    );
  }
  scans.sort((a, b) => a.label.localeCompare(b.label, 'en', { numeric: true }));
  const scan = await vscode.window.showQuickPick(scans, {
    title: 'Week 03 MRI scans (' + scans.length + ')',
    placeHolder: 'Search by patient or session ID',
    matchOnDescription: true,
  });
  if (scan) await vscode.commands.executeCommand('vscode.openWith', scan.uri, 'oasis.mriPair');
}

function activate(context) {
  const template = readFileSync(join(__dirname, 'viewer.html'), 'utf8');
  const provider = {
    openCustomDocument(uri) {
      return { uri, dispose() {} };
    },
    resolveCustomEditor(document, panel) {
      const webview = panel.webview;
      webview.options = { enableScripts: true, enableForms: false, localResourceRoots: [] };
      let disposed = false;
      const listener = webview.onDidReceiveMessage(async (message) => {
        if (message === 'choose') return openWeek3(document.uri.fsPath);
        if (message !== 'ready') return;
        let data;
        try {
          if (document.uri.scheme !== 'file') throw Error('Open a local MRI file.');
          data = await readVolume(document.uri.fsPath);
        } catch (error) {
          data = {
            error:
              error.code === 'ENOENT' && /\.nifti\.(hdr|img)$/i.test(document.uri.fsPath)
                ? 'Missing companion file. Keep the .nifti.hdr and .nifti.img with the same name in the same folder.'
                : error.message,
          };
        }
        if (!disposed) await webview.postMessage(data);
      });
      panel.onDidDispose(() => {
        disposed = true;
        listener.dispose();
      });
      webview.html = template.replaceAll('__NONCE__', randomBytes(18).toString('base64'));
    },
  };
  context.subscriptions.push(
    vscode.commands.registerCommand('oasis.openWeek3', () => openWeek3()),
    vscode.window.registerCustomEditorProvider('oasis.mriPair', provider),
  );
}

module.exports = { activate };
