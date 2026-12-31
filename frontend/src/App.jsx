import { useEffect, useState } from 'react'
import './App.css'

const EXAMPLES = [
  'Once upon a time',
  'A little fox found',
  'Mia and her best friend',
]

function SparkleIcon() {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true">
      <path d="M12 2l1.8 5.2L19 9l-5.2 1.8L12 16l-1.8-5.2L5 9l5.2-1.8L12 2z" />
      <path d="M19 15l.9 2.1L22 18l-2.1.9L19 21l-.9-2.1L16 18l2.1-.9L19 15z" />
    </svg>
  )
}

function App() {
  const [prompt, setPrompt] = useState('Once upon a time')
  const [maxTokens, setMaxTokens] = useState(100)
  const [temperature, setTemperature] = useState(0.8)
  const [story, setStory] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState('')
  const [health, setHealth] = useState(null)

  useEffect(() => {
    fetch('/api/health')
      .then((response) => response.ok ? response.json() : null)
      .then(setHealth)
      .catch(() => setHealth(null))
  }, [])

  async function generateStory(event) {
    event?.preventDefault()
    if (!prompt.trim()) {
      setError('Please enter a starting prompt.')
      return
    }

    setIsLoading(true)
    setError('')
    setStory('')

    try {
      const response = await fetch('/api/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt: prompt.trim(),
          max_new_tokens: maxTokens,
          temperature,
        }),
      })

      if (!response.ok) {
        const detail = await response.json().catch(() => null)
        throw new Error(detail?.detail || 'Story generation failed.')
      }

      const data = await response.json()
      setStory(data.story)
    } catch (requestError) {
      setError(requestError.message)
    } finally {
      setIsLoading(false)
    }
  }

  async function copyStory() {
    if (!story) return
    await navigator.clipboard.writeText(story)
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark"><SparkleIcon /></span>
          <div>
            <strong>TinyTales</strong>
            <small>AI Story Studio</small>
          </div>
        </div>
        <div className={`status ${health ? 'online' : ''}`}>
          <span />
          {health ? `Model ready · ${health.device.toUpperCase()}` : 'Connecting…'}
        </div>
      </header>

      <section className="workspace">
        <form className="control-panel" onSubmit={generateStory}>
          <div className="panel-heading">
            <p>STORY SETTINGS</p>
            <h1>Write a little wonder.</h1>
          </div>

          <label className="field-label" htmlFor="prompt">Starting prompt</label>
          <textarea
            id="prompt"
            value={prompt}
            onChange={(event) => setPrompt(event.target.value)}
            placeholder="Once upon a time..."
            maxLength={500}
          />
          <div className="character-count">{prompt.length}/500</div>

          <div className="examples">
            <span>Try a prompt</span>
            <div>
              {EXAMPLES.map((example) => (
                <button type="button" key={example} onClick={() => setPrompt(example)}>
                  {example}
                </button>
              ))}
            </div>
          </div>

          <div className="slider-group">
            <div className="slider-heading">
              <label htmlFor="length">Story length</label>
              <output>{maxTokens} tokens</output>
            </div>
            <input
              id="length"
              type="range"
              min="20"
              max="300"
              step="10"
              value={maxTokens}
              onChange={(event) => setMaxTokens(Number(event.target.value))}
            />
          </div>

          <div className="slider-group">
            <div className="slider-heading">
              <label htmlFor="temperature">Creativity</label>
              <output>{temperature.toFixed(1)}</output>
            </div>
            <input
              id="temperature"
              type="range"
              min="0.1"
              max="1.5"
              step="0.1"
              value={temperature}
              onChange={(event) => setTemperature(Number(event.target.value))}
            />
            <div className="slider-scale"><span>Steady</span><span>Wild</span></div>
          </div>

          {error && <div className="error" role="alert">{error}</div>}

          <button className="generate-button" type="submit" disabled={isLoading}>
            <SparkleIcon />
            {isLoading ? 'Weaving story…' : 'Generate story'}
          </button>
        </form>

        <section className="story-panel" aria-live="polite">
          {isLoading ? (
            <div className="empty-state loading-state">
              <div className="orb"><span /></div>
              <h2>Gathering tiny adventures…</h2>
              <p>The model is choosing the next words.</p>
            </div>
          ) : story ? (
            <article className="story-card">
              <div className="story-meta">
                <span>YOUR STORY</span>
                <button type="button" onClick={copyStory} title="Copy story">
                  <svg viewBox="0 0 24 24" aria-hidden="true">
                    <rect x="8" y="8" width="11" height="11" rx="2" />
                    <path d="M16 8V6a2 2 0 00-2-2H6a2 2 0 00-2 2v8a2 2 0 002 2h2" />
                  </svg>
                  Copy
                </button>
              </div>
              <div className="story-body">{story}</div>
              <button className="another-button" type="button" onClick={() => generateStory()}>
                Create another
              </button>
            </article>
          ) : (
            <div className="empty-state">
              <div className="empty-illustration">
                <span className="moon" />
                <span className="book"><i /><i /></span>
                <span className="star star-one">✦</span>
                <span className="star star-two">✦</span>
              </div>
              <h2>Your story begins here</h2>
              <p>Choose a prompt, tune the settings, and let a new tale appear.</p>
            </div>
          )}
        </section>
      </section>
    </main>
  )
}

export default App
