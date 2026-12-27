/** @type {import('tailwindcss').Config} */
export default {
    content: [
        "./index.html",
        "./src/**/*.{js,ts,jsx,tsx}",
    ],
    theme: {
        extend: {
            colors: {
                // Canonical Premium Healthcare SaaS Palette
                midnight: '#101C2C', // Midnight Navy - Primary Deep Canvas
                deepslate: '#172B4D', // Deep Slate - Primary Card & Panel Surface
                // Deep Slate & Midnight Hierarchy Mapped to Slate
                slate: {
                    50: '#F4F6F9',  // Pearl Grey (Light text / pill contrast)
                    100: '#E9EEF5', // Soft Pearl
                    200: '#D7E0EE', // Crisp readable text on dark
                    300: '#BAC8DD', // Secondary readable text
                    400: '#8E9FB8', // Secondary supporting text
                    500: '#647794', // Muted micro-labels
                    600: '#435775', // Subtle icons & dividers
                    700: '#2A3F60', // Card borders / elevated dividers
                    750: '#203452',
                    800: '#1C3154', // Elevated border on Deep Slate
                    850: '#172B4D', // Canonical Deep Slate
                    900: '#13233C', // Sub-Navy Surface
                    950: '#101C2C', // Canonical Midnight Navy
                },
                // Medical Teal: #087E8B (Primary Brand & Interactive Accent)
                teal: {
                    50: '#EDF8FA',
                    100: '#D5F0F4',
                    200: '#AFE2EA',
                    300: '#75CDD9',
                    400: '#25A3B3',
                    500: '#087E8B', // Canonical Medical Teal
                    600: '#076D78',
                    700: '#05565F',
                    800: '#044148',
                    900: '#022C31',
                    950: '#011B1E',
                },
                // Cyan aliased to Medical Teal for legacy component compatibility
                cyan: {
                    50: '#EDF8FA',
                    100: '#D5F0F4',
                    200: '#AFE2EA',
                    300: '#75CDD9',
                    400: '#25A3B3',
                    500: '#087E8B', // Medical Teal
                    600: '#076D78',
                    700: '#05565F',
                    800: '#044148',
                    900: '#022C31',
                    950: '#011B1E',
                },
                // Champagne Gold: #C6A66B (Restrained Luxury Accents)
                gold: {
                    50: '#FBF9F4',
                    100: '#F5EFE3',
                    200: '#ECDEC5',
                    300: '#DECAA1',
                    400: '#D2B77D',
                    500: '#C6A66B', // Canonical Champagne Gold
                    600: '#B08E50',
                    700: '#8E703A',
                    800: '#6C5329',
                    900: '#4A3718',
                    950: '#2D200B',
                },
                // Pearl Grey: #F4F6F9
                pearl: {
                    50: '#FFFFFF',
                    100: '#F8F9FB',
                    200: '#F4F6F9', // Canonical Pearl Grey
                    300: '#E4E8EF',
                    400: '#D1D8E3',
                    500: '#A9B4C4',
                },
                // Verified Green: #167D55 (Clinical Verified / Safety Passed)
                emerald: {
                    50: '#E8F6F0',
                    100: '#D1EFE2',
                    200: '#A9E2CA',
                    300: '#6CCCA4',
                    400: '#2BA472',
                    500: '#167D55', // Canonical Verified Green
                    600: '#116846',
                    700: '#0D5137',
                    800: '#093B28',
                    900: '#05271A',
                    950: '#021810',
                },
                // Warning Amber: #B7791F (Human Review Required / Safety Alert)
                amber: {
                    50: '#FEF8EE',
                    100: '#FDEFD6',
                    200: '#FBDFAB',
                    300: '#F7C974',
                    400: '#ECAE3C',
                    500: '#B7791F', // Canonical Warning Amber
                    600: '#996214',
                    700: '#7A4B0C',
                    800: '#5E3807',
                    900: '#3D2302',
                    950: '#261501',
                },
                // Error Red: #B42318 (Rejection / Fatal Safety Warning)
                rose: {
                    50: '#FDF2F2',
                    100: '#FCE4E4',
                    200: '#FAC8C8',
                    300: '#F59E9E',
                    400: '#EC6A6A',
                    500: '#B42318', // Canonical Error Red
                    600: '#951B12',
                    700: '#77130D',
                    800: '#5B0C07',
                    900: '#3D0603',
                    950: '#260201',
                },
                // Gray hierarchy
                gray: {
                    50: '#F4F6F9',  // Pearl Grey
                    100: '#E9EEF5',
                    200: '#D7E0EE',
                    300: '#BAC8DD',
                    400: '#8E9FB8',
                    500: '#647794',
                    600: '#435775',
                    700: '#2A3F60',
                    800: '#172B4D', // Deep Slate
                    900: '#101C2C', // Midnight Navy
                    950: '#09101A',
                }
            },
            fontFamily: {
                sans: ['Inter', 'system-ui', '-apple-system', 'BlinkMacSystemFont', 'Segoe UI', 'Roboto', 'sans-serif'],
                mono: ['JetBrains Mono', 'ui-monospace', 'SFMono-Regular', 'Menlo', 'Monaco', 'Consolas', 'monospace'],
            },
        },
    },
    plugins: [],
}
