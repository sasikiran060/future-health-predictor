export const organs = {
  Heart: {name: 'Heart', detail: 'The heart moves blood through two connected circuits, one to the lungs and one to the rest of the body.', color: '#a14346'},
  Lungs: {name: 'Lungs', detail: 'The lungs exchange oxygen and carbon dioxide across the thin surfaces of the alveoli.', color: '#bf8284'},
  Brain: {name: 'Brain', detail: 'The brain integrates sensation, coordinates movement and regulates functions throughout the body.', color: '#c09187'},
  Liver: {name: 'Liver', detail: 'The liver processes nutrients, produces bile and helps regulate the composition of circulating blood.', color: '#8f4940'},
  Kidney: {name: 'Kidneys', detail: 'The kidneys filter blood and regulate fluid and electrolyte balance.', color: '#a15456'},
  Diabetes: {name: 'Pancreas', detail: 'The pancreas releases digestive enzymes and hormones, including insulin.', color: '#c99b76'},
};

export const chapters = [
  ['intro', 'Introduction'],
  ['atlas', 'Anatomy'],
  ['heart', 'Cardiovascular'],
  ['vessel', 'Bloodstream'],
  ['lungs', 'Respiration'],
  ['organs', 'Organ systems'],
  ['lab', 'Research lab'],
];

export const secondsPerCycle = rate => 60 / rate;
export const advancePhase = (phase, elapsed, rate) => (phase + elapsed / secondsPerCycle(rate)) % 1;
export const pulse = phase => Math.pow(Math.max(0, Math.sin(Math.PI * phase)), 8);
export const movement = (phase, delta, enabled, rate) => enabled ? advancePhase(phase, delta, rate) : phase;
export const filterRules = (rules, support, confidence) =>
  rules.filter(rule => rule.support >= support && rule.confidence >= confidence);
