import { expect, it } from 'vitest'
import { site, siteFiles, siteTags } from './site.ts'

it('writes absolute addresses only when the site address is known', () => {
  expect(Object.keys(siteFiles(null))).toEqual(['robots.txt'])
  expect(siteFiles(null)['robots.txt']).not.toContain('Sitemap')
  const files = siteFiles('https://docs.example')
  expect(files['robots.txt']).toContain('Sitemap: https://docs.example/sitemap.xml')
  expect(files['sitemap.xml']).toContain('<loc>https://docs.example/</loc>')
  expect(siteTags('https://docs.example')).toContainEqual({
    tag: 'meta',
    attrs: { property: 'og:image', content: 'https://docs.example/og.png' },
  })
})

it('refuses a malformed site address', () => {
  expect(() => site('docs.example')).toThrow()
})
