import assert from 'node:assert/strict'
import { test } from 'node:test'
import { DATASET_KEYS, DATASETS, initialDataset, isDataset, modelLabel, needsLocalData } from '../src/lib/datasetChoice.ts'

test('a link naming the dataset wins over the stored choice', () => {
  assert.equal(initialDataset('?dataset=ieee_cis', 'paysim'), 'ieee_cis')
  assert.equal(initialDataset('?view=v2&dataset=paysim', 'ieee_cis'), 'paysim')
})

test('the stored choice is used when the link names none, and PaySim otherwise', () => {
  assert.equal(initialDataset('', 'ieee_cis'), 'ieee_cis')
  assert.equal(initialDataset('', null), 'paysim')
})

test('unknown names fall back instead of breaking the page', () => {
  assert.equal(initialDataset('?dataset=sparkov', 'nonsense'), 'paysim')
  assert.equal(isDataset('ieee_cis'), true)
  assert.equal(isDataset('IEEE-CIS'), false)
  assert.equal(isDataset(undefined), false)
})

test('only IEEE-CIS row-level pages need the data on this computer', () => {
  for (const page of ['live', 'queue', 'case', 'simulator']) {
    assert.equal(needsLocalData('ieee_cis', page), true)
    assert.equal(needsLocalData('paysim', page), false)
  }
  for (const page of ['overview', 'results', 'models', 'monitoring', 'settings']) {
    assert.equal(needsLocalData('ieee_cis', page), false)
  }
})

test('the top bar names the model for each dataset', () => {
  assert.equal(modelLabel('paysim', 'v3'), 'fraud_scorer/v3')
  assert.equal(modelLabel('paysim', null), DATASETS.paysim.model)
  assert.equal(modelLabel('ieee_cis', 'v3'), 'fraud_scorer/ieee_cis/v2')
  assert.deepEqual(DATASET_KEYS, ['paysim', 'ieee_cis'])
})
