import path from 'node:path'
import { fileURLToPath } from 'node:url'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const toPosix = (p) => p.split(path.sep).join('/')

/** @type {import('tailwindcss').Config} */
export default {
  content: [
    toPosix(path.join(__dirname, 'index.html')),
    toPosix(path.join(__dirname, 'src/**/*.{js,jsx}')),
  ],
  theme: {
    extend: {},
  },
  plugins: [],
}
