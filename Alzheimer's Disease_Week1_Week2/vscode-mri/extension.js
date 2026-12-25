'use strict';
const vscode = require('vscode');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { randomBytes } = require('node:crypto');
const { readPair } = require('./volume');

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
        if (message !== 'ready') return;
        let data;
        try {
          if (document.uri.scheme !== 'file') throw Error('Open the local copy of this MRI pair.');
          data = await readPair(document.uri.fsPath);
        } catch (error) {
          data = {
            error:
              error.code === 'ENOENT'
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
  context.subscriptions.push(vscode.window.registerCustomEditorProvider('oasis.mriPair', provider));
}

module.exports = { activate };
