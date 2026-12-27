#!/usr/bin/env python3
"""Publishes the assistant (home page and its calculations) to https://mabuy.vercel.app.

Needs VERCEL_TOKEN, VERCEL_TEAM_ID and VERCEL_PROJECT_ID in the environment.
"""
import base64
import json
import os
import sys
import urllib.error
import urllib.request

PROJECT_NAME = 'temporary-agile-rowan-17dfxan'
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
# Vercel serves the content of public/ from the root of the site.
SITE_FILES = (
    'public/index.html', 'public/assistant-core.js',
    'public/fonts/onest-latin.woff2', 'public/fonts/onest-cyrillic.woff2', 'public/fonts/OFL.txt',
    'vercel.json', 'package.json',
)


def build_payload():
    files = []
    for name in SITE_FILES:
        with open(os.path.join(ROOT_DIR, *name.split('/')), 'rb') as f:
            data = base64.b64encode(f.read()).decode('ascii')
        files.append({'file': name, 'data': data, 'encoding': 'base64'})
    return files


def deploy():
    settings = {name: os.environ.get(name, '') for name in ('VERCEL_TOKEN', 'VERCEL_TEAM_ID', 'VERCEL_PROJECT_ID')}
    missing = [name for name, value in settings.items() if not value]
    if missing:
        print('Not deployed, these variables are not set:', ', '.join(missing))
        return 1

    body = {
        'name': PROJECT_NAME,
        'project': settings['VERCEL_PROJECT_ID'],
        'target': 'production',
        'files': build_payload(),
    }
    req = urllib.request.Request(
        f"https://api.vercel.com/v13/deployments?teamId={settings['VERCEL_TEAM_ID']}",
        data=json.dumps(body).encode('utf-8'),
        headers={'Authorization': f"Bearer {settings['VERCEL_TOKEN']}", 'Content-Type': 'application/json'},
        method='POST',
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as res:
            data = json.loads(res.read().decode('utf-8'))
    except urllib.error.HTTPError as err:
        print('Not deployed, HTTP error', err.code, err.read().decode('utf-8'))
        return 1
    print('Deployment created, state:', data.get('readyState'), data.get('url'))
    return 0


if __name__ == '__main__':
    sys.exit(deploy())
