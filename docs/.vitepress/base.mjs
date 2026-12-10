export const base = process.env.DOCS_BASE || '/'
if (!/^\/(?:[^/?#\\]+\/)*$/.test(base) || base.split('/').some(s => s === '.' || s === '..')) {
  throw new Error('DOCS_BASE 必须是以 / 开头和结尾的站点路径，例如 /deepseek-ocr.rs/')
}
