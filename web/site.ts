import type { HtmlTagDescriptor, Plugin } from 'vite'

// What search engines and link previews read. Absolute addresses are only written when
// VITE_SITE_URL is set, so a build never points at a wrong site.

export function siteTags(origin: string): HtmlTagDescriptor[] {
  const image = `${origin}/og.png`
  return [
    { tag: 'link', attrs: { rel: 'canonical', href: `${origin}/` } },
    { tag: 'meta', attrs: { property: 'og:url', content: `${origin}/` } },
    { tag: 'meta', attrs: { property: 'og:image', content: image } },
    { tag: 'meta', attrs: { property: 'og:image:width', content: '1200' } },
    { tag: 'meta', attrs: { property: 'og:image:height', content: '630' } },
    { tag: 'meta', attrs: { property: 'og:image:alt', content: 'Document assistant: ask a document, see the source.' } },
    { tag: 'meta', attrs: { name: 'twitter:card', content: 'summary_large_image' } },
  ]
}

export function siteFiles(origin: string | null): Record<string, string> {
  const robots = 'User-agent: *\nAllow: /\n'
  if (!origin) return { 'robots.txt': robots }
  return {
    'robots.txt': `${robots}\nSitemap: ${origin}/sitemap.xml\n`,
    'sitemap.xml': `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>${origin}/</loc></url>
</urlset>
`,
  }
}

export function site(url: string | undefined): Plugin {
  const origin = url ? new URL(url).origin : null // throws on a malformed address
  return {
    name: 'site',
    apply: 'build',
    transformIndexHtml: (_html, { path }) => (origin && path === '/index.html' ? siteTags(origin) : []),
    generateBundle() {
      for (const [fileName, source] of Object.entries(siteFiles(origin))) {
        this.emitFile({ type: 'asset', fileName, source })
      }
    },
  }
}
