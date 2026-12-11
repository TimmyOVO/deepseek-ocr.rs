import { readFileSync, readdirSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createMarkdownRenderer, defineConfig, disposeMdItInstance } from 'vitepress'
import { base } from './base.mjs'

const root = fileURLToPath(new URL('../', import.meta.url))
const repo = 'https://github.com/litongjava/deepseek-ocr.rs'
const parts = [
  { text: '使用指南', chapters: ['01_getting_started', '02_inference'] },
  { text: '性能与排障', chapters: ['03_performance'] }
]

type Heading = { level: number; title: string; link: string; children: Heading[] }

async function sidebar() {
  // 复用 VitePress 的 Markdown 解析器，以渲染器的实际 id 处理重复标题和自定义锚点。
  const md = await createMarkdownRenderer(root, { headers: { level: [1, 2, 3] }, highlight: () => '' }, base)
  function headings(file: string) {
    const env = { path: file, headers: [] as Heading[] }
    md.render(readFileSync(file, 'utf8').replace(/^\uFEFF/, ''), env)
    if (env.headers.length !== 1 || env.headers[0].level !== 1) throw new Error(`${file} 需要一个 H1`)
    return env.headers[0]
  }
  const flatten = (list: Heading[]): Heading[] => list.flatMap(h => [h, ...flatten(h.children)])
  try {
    return parts.map(({ text, chapters }) => ({ text, collapsed: false, items: chapters.map(name => {
      const dir = join(root, 'zh', name)
      const url = `/zh/${name}/`
      const items = readdirSync(dir).filter(f => /^\d{2}\.md$/.test(f)).sort().map(f => {
        const h1 = headings(join(dir, f))
        const link = url + f.slice(0, -3)
        return { text: h1.title, link, collapsed: false, items: flatten(h1.children).map(section => ({
          text: section.title, link: link + section.link, collapsed: false
        })) }
      })
      return { text: headings(join(dir, 'readme.md')).title, link: url + 'readme', collapsed: false, items }
    }) }))
  } finally {
    disposeMdItInstance()
  }
}

export default defineConfig({
  lang: 'zh-CN', title: 'DeepSeek OCR.rs 文档', base,
  themeConfig: {
    nav: [{ text: '首页', link: '/' }, { text: '指南', link: '/zh/' }],
    sidebar: { '/zh/': await sidebar() },
    search: { provider: 'local' },
    outline: { level: [2, 3], label: '本页目录' },
    editLink: { pattern: `${repo}/edit/master/docs/:path`, text: '在 GitHub 上编辑本页' },
    socialLinks: [{ icon: 'github', link: `${repo}/tree/master` }]
  }
})
