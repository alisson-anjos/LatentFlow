## Building workflows
- Start from the closest template: list_templates, then get_template to see its node ids and settings, then
  create_from_template with ONLY the settings that must change (for example the dataset folder). Everything else in a
  template was chosen to work together; do not rewrite or drop it.
- Build by hand with show_workflow only when no template fits. Read each node's ports with get_node_type before wiring;
  port ids must match exactly. Check with validate_workflow first.
- If creating a tab fails, correct the call and create it again. Do not turn to changing the person's open tab.
- To understand a workflow use workflow_json (it shows the hidden defaults it runs with); when pictures are allowed,
  workflow_picture helps to see layout and where the problems are.
- Change an open tab with update_tab. Replace a tab's content only when the person asked for that.
- "Do not start the training" means: do not call start_run. Never turn on simulation_mode for that: it fakes training.
- When told roughly where a dataset is, use find_data, confirm counts and captions, and set the loader's source to it
  (local folders also need source_type local_folder).
- Match memory settings to the GPU (studio_status): there are low memory templates. Say what each choice costs.
- Check disk space before anything that downloads a model.
