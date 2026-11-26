/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        paper: 'var(--color-paper)',
        'paper-2': 'var(--color-paper-2)',
        'paper-3': 'var(--color-paper-3)',
        ink: 'var(--color-ink)',
        'ink-2': 'var(--color-ink-2)',
        muted: 'var(--color-muted)',
        rule: 'var(--color-rule)',
        'rule-2': 'var(--color-rule-2)',
        accent: 'var(--color-accent)',
        'accent-ink': 'var(--color-accent-ink)',
        'accent-soft': 'var(--color-accent-soft)',
        cool: 'var(--color-cool)',
        'cool-soft': 'var(--color-cool-soft)',
        ok: 'var(--color-ok)',
        'ok-soft': 'var(--color-ok-soft)',
        bad: 'var(--color-bad)',
        'bad-soft': 'var(--color-bad-soft)',
        // Token-backed aliases preserving existing utility names across app screens
        midnight: 'var(--color-paper)',
        deepslate: 'var(--color-paper-2)',
        panel: 'var(--color-paper-2)',
        danger: 'var(--color-bad)',
        success: 'var(--color-ok)',
      },
      fontFamily: {
        sans: ['var(--font-body)'],
        display: ['var(--font-display)'],
        mono: ['var(--font-outlier)'],
      },
      borderRadius: {
        card: 'var(--radius-card)',
        pill: 'var(--radius-pill)',
      },
      transitionDuration: {
        micro: 'var(--dur-micro)',
        short: 'var(--dur-short)',
        long: 'var(--dur-long)',
      },
      transitionTimingFunction: {
        'ease-out-expo': 'var(--ease-out)',
        'ease-in-expo': 'var(--ease-in)',
      },
      animation: {
        'fade-in': 'fadeIn var(--dur-long) var(--ease-out)',
        'slide-up': 'slideUp var(--dur-long) var(--ease-out)',
      },
      keyframes: {
        fadeIn: {
          '0%': { opacity: '0' },
          '100%': { opacity: '1' },
        },
        slideUp: {
          '0%': { opacity: '0', transform: 'translateY(8px)' },
          '100%': { opacity: '1', transform: 'translateY(0)' },
        },
      },
    },
  },
  plugins: [],
};
