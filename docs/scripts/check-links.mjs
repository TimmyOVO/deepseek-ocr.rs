import { readFileSync, readdirSync } from 'node:fs'
import { join, posix } from 'node:path'
import { fileURLToPath } from 'node:url'
import { parse } from 'parse5'
import { base } from '../.vitepress/base.mjs'

const dist = fileURLToPath(new URL('../.vitepress/dist/', import.meta.url))
const origin = 'https://docs.invalid'
const files = new Set()
const pages = new Map()
let problems = 0
function problem(message) { console.error(message); problems++ }

function scan(dir = '') {
  for (const entry of readdirSync(join(dist, dir), { withFileTypes: true })) {
    const path = posix.join(dir, entry.name)
    if (entry.isDirectory()) scan(path)
    else if (entry.isFile()) files.add(path)
  }
}

function inspect(path) {
  const ids = new Set(), links = new Set()
  function visit(node, inDoc = false) {
    const attrs = Object.fromEntries((node.attrs || []).map(({ name, value }) => [name, value]))
    inDoc ||= attrs.class?.split(/\s+/).includes('vp-doc')
    if (attrs.id) ids.add(attrs.id)
    if (node.tagName === 'a' && attrs.name) ids.add(attrs.name)
    if (inDoc && ['h2', 'h3'].includes(node.tagName) && !attrs.id) {
      problem(`${path}: <${node.tagName}> 缺少 id`)
    }
    if (['a', 'area', 'link'].includes(node.tagName) && attrs.href) links.add(attrs.href)
    if (attrs.src) links.add(attrs.src)
    for (const child of node.childNodes || []) visit(child, inDoc)
  }
  visit(parse(readFileSync(join(dist, path), 'utf8')))
  return { ids, links }
}

scan()
if (!files.has('index.html')) problem('缺少 index.html，请先构建文档')
for (const path of files) if (path.endsWith('.html')) pages.set(path, inspect(path))
for (const [from, { links }] of pages) {
  const page = new URL(base + from.replace(/(^|\/)index\.html$/, '$1'), origin)
  for (const href of links) {
    try {
      const url = new URL(href, page)
      if (url.origin !== origin) continue
      if (!url.pathname.startsWith(base)) throw new Error('超出 DOCS_BASE')
      const path = decodeURIComponent(url.pathname.slice(base.length))
      const target = [path, path + '.html', posix.join(path, 'index.html')].find(f => files.has(f))
      if (!target) throw new Error('目标文件不存在')
      if (url.hash && pages.has(target) && !pages.get(target).ids.has(decodeURIComponent(url.hash.slice(1)))) {
        throw new Error('目标锚点不存在')
      }
    } catch (error) { problem(`${from}: ${href} — ${error.message}`) }
  }
}
console.log(`pages=${pages.size} problems=${problems}`)
if (problems) process.exitCode = 1
