document.querySelectorAll('.upload-box input').forEach(input=>{
  input.addEventListener('change',()=>{
    const box=input.closest('.upload-box');
    if(input.files.length) box.querySelector('strong').textContent=input.files[0].name;
  });
});
