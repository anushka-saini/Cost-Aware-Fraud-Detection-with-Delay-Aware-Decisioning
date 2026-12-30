// Demo wallet: a phone-style payments app that asks the decisions API
// (POST /v1/decisions) before every payment, and runs the one-time-code
// check when the answer is STEP_UP. Plain JavaScript, no build step
// (build.mjs only copies it for static hosting).

const config = window.DEMO_CONFIG
const LOCAL_API = /localhost|127\.0\.0\.1/.test(config.apiUrl)
// A free hosting plan puts a sleeping API to work again on the first
// request, which can take up to a minute.
const STARTING = 'Starting the server, this can take up to a minute.'
const HEALTH_WAIT_MS = 30000
const HEALTH_RETRY_MS = 3000
const HEALTH_GIVE_UP_MS = 300000
const $ = (id) => document.getElementById(id)
const money = new Intl.NumberFormat('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })

const ICONS = {
  allow: '<svg viewBox="0 0 24 24"><path d="M5 12.5 10 17.5 19 7.5" /></svg>',
  block: '<svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18" /></svg>',
  held: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9" /><path d="M12 7v5l3 2" /></svg>',
}

const state = {
  presets: [],
  accounts: {},          // sender name -> { balance, step, recorded }
  recipients: {},        // recipient name -> { balance }
  sender: null,
  preset: null,          // the preset whose exact transaction is in the form, if unchanged
  decision: null,
  sent: 0,
}


async function call(path, body, idempotencyKey) {
  const headers = { 'Content-Type': 'application/json', 'X-API-Key': config.apiKey }
  if (idempotencyKey) headers['Idempotency-Key'] = idempotencyKey
  const response = await fetch(config.apiUrl + path, { method: body ? 'POST' : 'GET', headers, body: body && JSON.stringify(body) })
  const data = await response.json().catch(() => ({}))
  if (!response.ok) {
    const error = new Error(typeof data.detail === 'string' ? data.detail : `The API returned HTTP ${response.status}`)
    error.status = response.status
    throw error
  }
  return data
}

// A payment is sent with a fresh idempotency key. If the network drops, the
// retry reuses the key, so the API answers once and never scores it twice.
async function decide(transaction) {
  const key = crypto.randomUUID()
  const body = { transaction, client_reference: `demo-${++state.sent}` }
  try {
    return await call('/v1/decisions', body, key)
  } catch (error) {
    if (error.status) throw error
    return call('/v1/decisions', body, key)
  }
}

async function health() {
  try {
    const response = await fetch(`${config.apiUrl}/health`, { signal: AbortSignal.timeout(HEALTH_WAIT_MS) })
    return response.ok ? await response.json() : null
  } catch {
    return null
  }
}

function showStarting() {
  $('api-state').textContent = 'starting…'
  $('form-note').textContent = STARTING
}

// Keeps asking until the API answers, so a sleeping server shows a message
// instead of an error.
async function checkApi() {
  const badge = $('api-state')
  const startedAt = Date.now()
  const slow = setTimeout(showStarting, 1500)
  while (Date.now() - startedAt < HEALTH_GIVE_UP_MS) {
    const answer = await health()
    if (answer) {
      clearTimeout(slow)
      badge.textContent = `API up, model ${answer.model.version}`
      badge.className = 'api-state ok'
      if ($('form-note').textContent === STARTING) $('form-note').textContent = ''
      return
    }
    showStarting()
    await new Promise((resolve) => setTimeout(resolve, HEALTH_RETRY_MS))
  }
  clearTimeout(slow)
  badge.textContent = 'API not reachable'
  badge.className = 'api-state down'
  $('form-note').textContent = ''
}


function show(screen) {
  for (const id of ['screen-send', 'screen-checking', 'screen-otp', 'screen-result']) $(id).classList.toggle('hidden', id !== screen)
}

function showTech(d) {
  const rows = d ? [
    ['decision', d.decision], ['status', d.status], ['final', d.final_decision ?? 'waiting for the code'],
    ['fraud probability', d.fraud_probability?.toPrecision(3)], ['model', `${d.model.name} ${d.model.version} (${d.model.tier})`],
    ['policy version', d.policy_version], ['rules matched', d.rule_hits.map((h) => h.rule_id).join(', ') || 'none'],
    ['time', `${d.latency_ms} ms`], ['decision id', d.decision_id], ['idempotency key', d.idempotency_key],
  ] : []
  $('tech-list').innerHTML = ''
  for (const [k, v] of rows) {
    const dt = document.createElement('dt'); dt.textContent = k
    const dd = document.createElement('dd'); dd.textContent = v
    $('tech-list').append(dt, dd)
  }
}

function showResult(kind, title, amount, summary, reasons) {
  $('result-icon').className = `result-icon ${kind === 'held' ? 'review' : kind}`
  $('result-icon').innerHTML = ICONS[kind]
  $('result-title').textContent = title
  $('result-amount').textContent = amount == null ? '' : money.format(amount)
  $('result-summary').textContent = summary
  $('result-reasons').innerHTML = ''
  for (const reason of reasons) {
    const li = document.createElement('li'); li.textContent = reason
    $('result-reasons').append(li)
  }
  show('screen-result')
}

const reasonsOf = (d) => d.reasons.map((r) => r.message)

function settle(decision, amount) {
  if (decision.decision === 'APPROVE' || decision.final_decision === 'APPROVE') {
    const account = state.accounts[state.sender]
    if (account.recorded) account.balance = Math.max(0, account.balance - amount)
    renderSender()
  }
}


function transactionFromForm() {
  const recipient = $('recipient').value
  const amount = Number($('amount').value.replace(/,/g, ''))
  if (!recipient) return { error: 'Choose who to pay.' }
  if (!Number.isFinite(amount) || amount <= 0) return { error: 'Enter an amount above zero.' }
  const p = state.preset
  if (p && p.transaction.nameDest === recipient && p.transaction.amount === amount && p.transaction.nameOrig === state.sender) {
    return { transaction: p.transaction }
  }
  // Free entry: balances follow from the sender's balance and the recipient's.
  const account = state.accounts[state.sender]
  if (account.recorded && amount > account.balance) return { error: `Not enough money: the balance is ${money.format(account.balance)}.` }
  const shop = recipient.startsWith('M')
  const before = state.recipients[recipient].balance
  return {
    transaction: {
      step: account.step, type: shop ? 'PAYMENT' : 'TRANSFER', amount, nameOrig: state.sender, nameDest: recipient,
      oldbalanceOrg: account.balance, newbalanceOrig: account.recorded ? account.balance - amount : 0,
      oldbalanceDest: shop ? 0 : before, newbalanceDest: shop ? 0 : before + amount,
    },
  }
}

async function send(event) {
  event.preventDefault()
  const { transaction, error } = transactionFromForm()
  $('form-note').textContent = error ?? ''
  if (error) return
  show('screen-checking')
  showTech(null)
  try {
    const [decision] = await Promise.all([decide(transaction), new Promise((r) => setTimeout(r, 700))])
    state.decision = { ...decision, amount: transaction.amount }
    showTech(decision)
    if (decision.decision === 'APPROVE') {
      settle(decision, transaction.amount)
      showResult('allow', 'Payment sent', transaction.amount, decision.summary, [])
    } else if (decision.decision === 'BLOCK') {
      showResult('block', 'Payment blocked', transaction.amount, decision.summary, reasonsOf(decision))
    } else {
      startOtp(decision)
    }
  } catch (err) {
    show('screen-send')
    $('form-note').textContent = sendError(err)
  }
}

function sendError(err) {
  if (err.status === 401 || err.status === 403) return 'The API refused the demo key. Run the API in development or demo mode.'
  if (err.status) return `The API answered: ${err.message}`
  if (LOCAL_API) return `Could not reach the API at ${config.apiUrl}. Is it running?`
  return 'Could not reach the server. It may still be starting; try again in a minute.'
}

function startOtp(decision) {
  $('otp').value = ''
  $('otp-note').textContent = ''
  $('otp-reason').textContent = decision.summary
  const code = decision.step_up?.simulated_code
  $('sms').innerHTML = '<div class="from">Simulated text message</div>'
  $('sms').append(code ? `Demo wallet: your code is ${code}. It expires in 5 minutes.` : 'A code was sent to your phone.')
  show('screen-otp')
  $('otp').focus()
}

async function verify(body) {
  const d = state.decision
  try {
    const result = await call(`/v1/decisions/${d.decision_id}/verify`, body)
    showTech({ ...d, status: result.status, final_decision: result.final_decision })
    if (result.result === 'passed') {
      settle({ final_decision: 'APPROVE' }, d.amount)
      showResult('allow', 'Payment sent', d.amount, 'Thanks for confirming. The payment went through.', [])
    } else if (result.result === 'wrong_code') {
      $('otp-note').textContent = `That code is wrong. ${result.attempts_left} ${result.attempts_left === 1 ? 'try' : 'tries'} left.`
    } else {
      const why = result.result === 'abandoned' ? 'You cancelled the check.' : 'The code was wrong three times.'
      showResult('held', 'Payment on hold', d.amount, `${why} An analyst will review the payment.`, reasonsOf(d))
    }
  } catch (err) {
    if (err.status === 409) {
      showResult('held', 'Payment on hold', d.amount, 'The code expired. An analyst will review the payment.', reasonsOf(d))
    } else {
      $('otp-note').textContent = err.message
    }
  }
}


function renderSender() {
  const account = state.accounts[state.sender]
  $('from-name').textContent = `Account ${state.sender}`
  $('from-balance').textContent = account.recorded ? `Balance ${money.format(account.balance)}` : 'Balance not recorded in the test data'
}

function choosePreset(p) {
  state.preset = p
  state.sender = p.transaction.nameOrig
  $('recipient').value = p.transaction.nameDest
  $('amount').value = String(p.transaction.amount)
  $('form-note').textContent = ''
  renderSender()
}

async function init() {
  checkApi()
  const data = await fetch('presets.json').then((r) => r.json())
  state.presets = data.presets
  for (const p of state.presets) {
    const t = p.transaction
    state.accounts[t.nameOrig] = { balance: t.oldbalanceOrg, step: t.step, recorded: t.oldbalanceOrg > 0 }
    state.recipients[t.nameDest] = { balance: t.oldbalanceDest }
    const button = document.createElement('button')
    button.type = 'button'
    button.className = 'preset'
    button.innerHTML = '<span><span class="title"></span><br><span class="meta"></span></span><span class="amount"></span>'
    button.querySelector('.title').textContent = p.title
    button.querySelector('.meta').textContent = `${t.type.replace('_', '-').toLowerCase()} to ${t.nameDest}`
    button.querySelector('.amount').textContent = money.format(t.amount)
    button.addEventListener('click', () => choosePreset(p))
    $('preset-list').append(button)

    const option = document.createElement('option')
    option.value = t.nameDest
    option.textContent = `${t.nameDest} (${t.nameDest.startsWith('M') ? 'shop' : 'person'})`
    $('recipient').append(option)
  }
  // Free entry starts from the account whose balance the data records.
  state.sender = (state.presets.find((p) => p.transaction.oldbalanceOrg > 0 && !p.actual_fraud) ?? state.presets[0]).transaction.nameOrig
  renderSender()
  $('amount').addEventListener('input', () => { $('form-note').textContent = '' })
}

$('send-form').addEventListener('submit', send)
$('otp-form').addEventListener('submit', (e) => {
  e.preventDefault()
  const code = $('otp').value.trim()
  if (!/^\d{6}$/.test(code)) { $('otp-note').textContent = 'Enter the six digits.'; return }
  verify({ code })
})
$('otp-cancel').addEventListener('click', () => verify({ abandoned: true }))
$('done').addEventListener('click', () => { state.preset = null; $('amount').value = ''; show('screen-send') })
init()
